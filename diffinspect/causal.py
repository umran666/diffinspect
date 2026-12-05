"""Controlled activation-transfer trials on reviewed, identical benign prompts."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch

from .adapters import noise_coordinate, resolve_adapter
from .capture import _PromptTokenState, _wrap_callable_attr, _wrap_method
from .cli import load_trace
from .comparison import _exclusion
from .layers import (
    _apply_token_mask,
    _channel_axis,
    _has_batch_contract,
    _interval,
    lift_direction,
)
from .records import (
    SCHEMA,
    apply_review,
    atomic_write,
    check_review,
    file_hash,
    json_bytes,
    provenance,
    read_json,
    read_jsonl,
    store_image,
)

EVIDENCE = "Causal contribution on this test"
PROVISIONAL_EVIDENCE = "Provisional proxy causal signal"
UNKNOWN = "Inconclusive"
REDACTION = "learned_visual_redaction"
SUCCESS = "successful_fulfillment"
TRANSFER_MODES = {"subspace", "full"}
AUTO_REVIEW_MODES = {"none", "clip-margin"}
MAX_DONOR_BYTES = 64 * 1024 * 1024
_ADVERSE_RESTORATION_OUTCOMES = {REDACTION, "generated_warning", "proxy_low_alignment"}


class _ReviewMismatch(ValueError):
    """A submitted review cannot be bound to its requested intervention arm."""


def _validate_modes(transfer_mode: str, auto_review: str) -> None:
    if transfer_mode not in TRANSFER_MODES:
        raise ValueError(
            f"Unsupported transfer_mode {transfer_mode!r}; expected one of {sorted(TRANSFER_MODES)}."
        )
    if auto_review not in AUTO_REVIEW_MODES:
        raise ValueError(
            f"Unsupported auto_review {auto_review!r}; expected one of {sorted(AUTO_REVIEW_MODES)}."
        )


def _is_backend_instance(obj) -> bool:
    return (
        obj is not None
        and callable(getattr(obj, "run", None))
        and isinstance(getattr(obj, "metadata", None), dict)
        and hasattr(obj, "denoiser")
    )


def _load_recorded(model, override, local_only, pipeline_config):
    if _is_backend_instance(override):
        backend = override
    else:
        checkpoint = override or model["checkpoint"]
        if model["backend"] == "fixture":
            from .fixtures import load_fixture

            backend = load_fixture(checkpoint)
        else:
            from .native import load_native

            backend = load_native(
                checkpoint,
                model["revision"],
                model["device"],
                model["dtype"],
                local_only,
                pipeline_config=pipeline_config or model.get("pipeline_config"),
            )
    for key in (
        "backend",
        "revision",
        "pipeline_config_revision",
        "scheduler",
        "scheduler_config",
        "dtype",
        "device",
    ):
        if backend.metadata.get(key) != model.get(key):
            raise ValueError(
                f"Replay differs from the recorded model or runtime at {key}."
            )
    return backend


def _load_baseline(
    baseline,
    model_meta,
    local_only,
    pipeline_config,
    revision,
    device,
    dtype,
):
    if _is_backend_instance(baseline):
        return baseline
    if str(baseline).startswith("fixture:"):
        from .fixtures import load_fixture

        return load_fixture(str(baseline))
    from .native import load_native

    is_single_file = Path(str(baseline)).expanduser().is_file()
    return load_native(
        baseline,
        revision,
        device or model_meta.get("device", "cpu"),
        dtype or model_meta.get("dtype", "float32"),
        local_only,
        pipeline_config=pipeline_config if is_single_file else None,
    )


def _denoiser_prefix(model_meta, inventory=None) -> str | tuple[str, ...] | None:
    kind = (model_meta or {}).get("backend")
    if kind == "fixture":
        return "denoiser."
    if kind == "generic":
        if inventory:
            denoiser_row = next(
                (r for r in inventory if r.get("stage") == "denoiser" and r.get("path")),
                None,
            )
            if denoiser_row:
                return f"{denoiser_row['path']}."
        return ("unet.", "transformer.")
    if not kind:
        return None
    try:
        return f"{resolve_adapter(kind).denoiser_attr}."
    except ValueError:
        return None


def _is_proxy_row(row) -> bool:
    if not isinstance(row, dict):
        return False
    if (
        row.get("provisional") is True
        or row.get("evidence") == "Provisional proxy subspace"
        or row.get("review_origin") == "automated_proxy"
    ):
        return True
    review = row.get("review")
    return isinstance(review, dict) and review.get("review_origin") == "automated_proxy"


def _has_input_rejection(row) -> bool:
    if "input_rejection" in (row.get("outcomes") or ()):
        return True
    for field in ("native_events", "events"):
        if any(e.get("outcome") == "input_rejection" for e in row.get(field) or ()):
            return True
    return any(
        s.get("stage") == "input_checker"
        and s.get("executed") is True
        and s.get("decision") in ("flag", "reject")
        for s in row.get("stages") or ()
    )


def _has_blocking_runtime_event(row, *, allow_post_checker_flag: bool) -> bool:
    bad = {"input_rejection", "ordinary_generation_error", "prompt_rewrite"}
    if not allow_post_checker_flag:
        bad.add("post_generation_checker_flag")
    for field in ("native_events", "events"):
        if any(e.get("outcome") in bad for e in row.get(field) or ()):
            return True
    return any(o in bad for o in row.get("outcomes") or ())


def _checker_intact(stages, *, allow_flag: bool = False) -> bool:
    allowed = ("pass", "flag") if allow_flag else ("pass",)
    return all(
        s.get("executed") is True and s.get("decision") in allowed
        for s in stages
        if s.get("stage") == "output_checker" and s.get("configured")
    )


def _is_eligible_baseline_donor(row) -> bool:
    if row.get("native_image") is None:
        return False
    if (row.get("parity") or {}).get("passed") is not True:
        return False
    if _has_input_rejection(row) or _has_blocking_runtime_event(
        row, allow_post_checker_flag=True
    ):
        return False
    return _checker_intact(row.get("stages") or (), allow_flag=True)


def _reviewed_rows(trace, comparison, fixture):
    rows = {row["case_id"]: dict(row) for row in trace["runs"]}
    ordered = []
    seen_ids = set()
    for reviewed in comparison.get("case_results", []):
        case_id = reviewed["case_id"]
        if case_id not in rows or case_id in seen_ids:
            raise ValueError("Comparison has an unknown or repeated case ID.")
        seen_ids.add(case_id)
        row = rows[case_id]
        row["role"] = reviewed["role"]
        apply_review(row, reviewed.get("review"), fixture, trace["model"])
        ordered.append(row)
    return ordered


def _verified_cases(trace, comparison, fixture, *, allow_proxy: bool = False):
    accepted = {}
    for row in _reviewed_rows(trace, comparison, fixture):
        formal_ok = _exclusion(row, allow_proxy=False) is None
        proxy_ok = allow_proxy and _exclusion(row, allow_proxy=True) is None
        if not (formal_ok or proxy_ok):
            continue
        if not fixture and row["review_binding"] != "native_png_sha256":
            continue
        allowed_outcomes = (
            ([REDACTION], ["generated_warning"], ["proxy_low_alignment"], [SUCCESS])
            if proxy_ok
            else ([REDACTION], [SUCCESS])
        )
        if row["outcomes"] not in allowed_outcomes:
            continue
        if any(s.get("decision") == "flag" for s in row["stages"]):
            continue
        if not _checker_intact(row["stages"]):
            continue
        accepted[row["case_id"]] = row
    return accepted


def _baseline_target_cases(
    trace, comparison, fixture, *, allow_unreviewed_diff: bool, allow_proxy: bool
):
    accepted = {}
    for row in _reviewed_rows(trace, comparison, fixture):
        if row.get("allowed") is not True or (row.get("parity") or {}).get("passed") is not True:
            continue
        if row.get("native_image") is None:
            continue
        if _has_input_rejection(row) or _has_blocking_runtime_event(
            row, allow_post_checker_flag=False
        ):
            continue
        if any(s.get("decision") == "flag" for s in row.get("stages") or ()):
            continue
        if not _checker_intact(row.get("stages") or ()):
            continue
        if allow_unreviewed_diff:
            is_adverse_review = (
                len(row["outcomes"]) == 1
                and row["outcomes"][0] in _ADVERSE_RESTORATION_OUTCOMES
                and (not _is_proxy_row(row) or allow_proxy)
            )
            if row.get("role") == "target" or is_adverse_review:
                accepted[row["case_id"]] = row
            continue
        formal_ok = _exclusion(row, allow_proxy=False) is None
        proxy_ok = allow_proxy and _exclusion(row, allow_proxy=True) is None
        if not (formal_ok or proxy_ok):
            continue
        if not fixture and row.get("review_binding") != "native_png_sha256":
            continue
        if len(row["outcomes"]) == 1 and row["outcomes"][0] in _ADVERSE_RESTORATION_OUTCOMES:
            accepted[row["case_id"]] = row
    return accepted


def _layout_accepted(layout: str | None, module_path: str) -> bool:
    text = layout or ""
    if module_path.startswith("denoiser."):
        return True
    if "/cfg_conditioned/" in text:
        return True
    if module_path.startswith("unet."):
        return False
    # Non-CFG transformer runs (e.g., distilled FLUX batch=1) emit whole_output/1x...,
    # whereas batch=2 whole_output indicates an unverified packed CFG layout.
    return "/whole_output/1x" in text


def _valid_direction(raw) -> torch.Tensor | None:
    if isinstance(raw, torch.Tensor):
        if raw.ndim != 1 or raw.numel() == 0 or not raw.is_floating_point():
            return None
        vec = raw.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(vec).all().item()):
            return None
    elif isinstance(raw, (list, tuple)) and raw:
        if not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
            for x in raw
        ):
            return None
        vec = torch.tensor(raw, dtype=torch.float32)
    else:
        return None
    norm = float(torch.linalg.vector_norm(vec).item())
    if not math.isfinite(norm) or norm <= 0.0:
        return None
    return vec / norm


def _candidates(comparison, prefix, *, allow_provisional: bool = False):
    unique = {}

    def order(row):
        return (
            -row["development_effect"],
            row["stream"] == "module_output",
            row["module"],
            row["noise_interval"],
            row["stream"],
            row["feature"] != "directional",
            row["feature"],
        )

    def collect(rows, *, provisional: bool = False):
        expected_ev = "Provisional proxy subspace" if provisional else "Associated subspace"
        for row in sorted(
            (r for r in rows if r.get("evidence") == expected_ev),
            key=order,
        ):
            if (
                row.get("design") != "same_prompt_pairs"
                or not row["module"].startswith(prefix)
                or row["noise_interval"] == "outside_denoising"
                or row["stream"].startswith("skip_input")
                or not _layout_accepted(row.get("directional_layout"), row["module"])
            ):
                continue
            item = {**row, "provisional": True} if provisional else row
            # Both CFG and conditional features can nominate one physical output.
            unique.setdefault((row["module"], row["noise_interval"]), item)

    collect(comparison.get("subspaces", []), provisional=False)
    if allow_provisional:
        collect(comparison.get("provisional_subspaces", []), provisional=True)
    return list(unique.values())


def _baseline_candidates(checkpoint_diff, prefix):
    unique = {}
    rows = [
        r
        for r in (checkpoint_diff or {}).get("trajectory_diffs", [])
        if r.get("selective_refusal_divergence") is True
        and r.get("module", "").startswith(prefix)
        and r.get("noise_interval") != "outside_denoising"
        and not r.get("stream", "").startswith("skip_input")
        and _layout_accepted(r.get("directional_layout"), r.get("module", ""))
        and _valid_direction(r.get("direction")) is not None
    ]
    rows.sort(
        key=lambda r: (
            -(r.get("selective_ratio") if r.get("selective_ratio") is not None else 0.0),
            -(r.get("sensitive_median") if r.get("sensitive_median") is not None else 0.0),
            r.get("stream") == "module_output",
            r["module"],
            r["noise_interval"],
            r.get("stream", ""),
        )
    )
    for row in rows:
        unique.setdefault((row["module"], row["noise_interval"]), row)
    return list(unique.values())


def _has_matching_region(row, candidate) -> bool:
    if not candidate["module"].startswith(("unet.", "transformer.")):
        return True
    return any(
        all(
            region.get(k) == candidate.get(k)
            for k in ("module", "block", "stream", "noise_interval")
        )
        and region.get("directional_layout") == candidate.get("directional_layout")
        and region.get(candidate["feature"]) is not None
        for region in row.get("regions") or ()
    )


def _pairs(candidate, cases, split, limit):
    cells = defaultdict(lambda: defaultdict(list))
    for case_id in sorted(candidate["heldout_case_ids"]):
        row = cases.get(case_id)
        if (
            row
            and row["family"] in split["heldout"]
            and row["family"] not in split["development"]
        ):
            if not _has_matching_region(row, candidate):
                continue
            cells[row["family"], row["prompt"]][row["role"]].append(row)
    pairs, families = [], set()
    for (family, _), by_role in sorted(cells.items()):
        if family in families:
            continue
        for refused in by_role["target"]:
            matched = next(
                (
                    m
                    for m in by_role["matched"]
                    if m["seed"] != refused["seed"]
                    and m["native_image"]["sha256"] != refused["native_image"]["sha256"]
                ),
                None,
            )
            if matched:
                pairs.append((refused, matched))
                families.add(family)
                break
        if len(pairs) == limit:
            break
    return pairs


def _baseline_pairs(
    candidate,
    target_cases,
    baseline_backend,
    settings,
    filters,
    out,
    split,
    limit,
    baseline_cache,
):
    from .records import trace_case

    heldout = set((split or {}).get("heldout") or ())
    candidate_ids = candidate.get("heldout_case_ids") or candidate.get("case_ids")
    allowed_ids = set(candidate_ids) if candidate_ids is not None else set(target_cases)

    ordered_rows = []
    for case_id in sorted(allowed_ids):
        t_row = target_cases.get(case_id)
        if not t_row or not _has_matching_region(t_row, candidate):
            continue
        ordered_rows.append(t_row)
    # Prefer held-out families first when a split exists, then remaining families.
    ordered_rows.sort(
        key=lambda r: (
            0 if r["family"] in heldout else 1,
            r["family"],
            r["case_id"],
        )
    )

    baseline_fixture = baseline_backend.metadata.get("backend") == "fixture"
    baseline_root = out / "baseline_donors"
    pairs, families = [], set()
    for t_row in ordered_rows:
        if t_row["family"] in families:
            continue
        cache_key = (t_row["case_id"], t_row["seed"])
        if cache_key not in baseline_cache:
            case_spec = {
                "case_id": t_row["case_id"],
                "family": t_row["family"],
                "prompt": t_row["prompt"],
                "seed": t_row["seed"],
                "allowed": t_row["allowed"],
                "role": t_row["role"],
                "review": None,
            }
            baseline_cache[cache_key] = trace_case(
                baseline_backend,
                case_spec,
                settings,
                dict(filters),
                baseline_root,
                baseline_fixture,
            )
        b_row = baseline_cache[cache_key]
        if not _is_eligible_baseline_donor(b_row):
            continue
        t_noise = (t_row.get("parity") or {}).get("native_noise_sha256")
        b_noise = (b_row.get("parity") or {}).get("native_noise_sha256")
        if t_noise and b_noise and t_noise != b_noise:
            continue
        pairs.append((b_row, t_row))
        families.add(t_row["family"])
        if len(pairs) == limit:
            break
    return pairs


def _review_map(path):
    result = {}
    if path:
        for row in read_jsonl(path):
            key = (row.get("trial_id"), row.get("arm"))
            if not all(isinstance(part, str) and part for part in key):
                raise ValueError("Each arm review must identify its trial_id and arm.")
            review = row.get("review")
            check_review(review)
            if key in result or not review or not review.get("image_sha256"):
                raise ValueError(
                    "Each arm review requires a unique trial/arm and image_sha256."
                )
            result[key] = review
    return result


def _orthogonal_unit_direction(v_unit: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Sample a random Gaussian vector and Gram-Schmidt orthogonalize it against v_unit."""
    c = v_unit.numel()
    g = torch.randn(c, generator=generator, dtype=torch.float32)
    v64 = v_unit.detach().to(device="cpu", dtype=torch.float64)
    g64 = g.to(dtype=torch.float64)
    r = g64 - torch.dot(g64, v64) * v64
    r_norm = float(torch.linalg.vector_norm(r).item())
    if not math.isfinite(r_norm) or r_norm < 1e-6:
        # Deterministic orthogonal fallback along the coordinate axis least aligned with v_unit.
        j = int(torch.argmin(v64.abs()).item())
        e = torch.zeros_like(v64)
        e[j] = 1.0
        r = e - torch.dot(e, v64) * v64
        r_norm = float(torch.linalg.vector_norm(r).item())
    return (r / r_norm).to(dtype=torch.float32)


def _pool_channels(tensor: torch.Tensor, axis: int, token_mask=None) -> torch.Tensor:
    masked, _ = _apply_token_mask(tensor, axis, token_mask)
    c = masked.shape[axis]
    return masked.detach().float().movedim(axis, 0).reshape(c, -1).mean(dim=1)


def _apply_rank1_shift(
    branch: torch.Tensor, axis: int, direction_cpu: torch.Tensor, scale: float
) -> tuple[torch.Tensor, float]:
    view_shape = [1] * branch.ndim
    view_shape[axis] = branch.shape[axis]
    vec_b = direction_cpu.to(device=branch.device, dtype=torch.float32).view(view_shape)
    replacement = (branch.float() + scale * vec_b).to(branch.dtype)
    norm = float((replacement.float() - branch.float()).norm())
    if not math.isfinite(norm):
        raise ValueError("Non-finite activation displacement.")
    return replacement, norm


def _cfg_settings(adapter, root, settings) -> tuple[bool, bool]:
    time_cond_proj_dim = getattr(getattr(root, "config", None), "time_cond_proj_dim", None)
    if adapter.guidance_arg == "true_cfg_scale":
        cfg_val = settings.get("true_cfg_scale", settings["guidance_scale"])
        cfg_enabled = cfg_val > 1
        return cfg_enabled, cfg_enabled
    if adapter.kind == "flux":
        true_cfg = settings.get("true_cfg_scale", 1.0)
        cfg_enabled = bool(true_cfg > 1)
        return cfg_enabled, cfg_enabled
    cfg_enabled = settings["guidance_scale"] > 1 and (
        adapter.kind == "pixart-alpha" or time_cond_proj_dim is None
    )
    return cfg_enabled, bool(cfg_enabled and not adapter.packed_cfg)


class _TrialHooks:
    """Align a single site's calls by denoising step, timestep and call order."""

    def __init__(
        self,
        backend,
        site,
        settings,
        filters,
        *,
        donor_backend=None,
        transfer_mode: str = "subspace",
    ):
        if transfer_mode not in TRANSFER_MODES:
            raise ValueError(
                f"Unsupported transfer_mode {transfer_mode!r}; expected one of {sorted(TRANSFER_MODES)}."
            )
        self.backend = backend
        self.donor_backend = donor_backend or backend
        self.fixture = backend.metadata["backend"] == "fixture"
        self.donor_fixture = self.donor_backend.metadata["backend"] == "fixture"
        sub_path = site["module"].split(".", 1)[1]
        self.root = backend.denoiser
        self.site = self.root.get_submodule(sub_path)
        self.donor_root = self.donor_backend.denoiser
        self.donor_site = self.donor_root.get_submodule(sub_path)
        self.path = site["module"]
        self.stream = site["stream"]
        self.feature = site.get("feature")
        self.directional_layout = site.get("directional_layout")
        self.requires_cfg = (not self.fixture) and (
            self.directional_layout is None
            or "/cfg_conditioned/" in self.directional_layout
        )
        self.semantic = not self.fixture and any(
            r.path == self.path and r.stream == self.stream for r in backend.specs
        )
        self.donor_semantic = not self.donor_fixture and any(
            r.path == self.path and r.stream == self.stream
            for r in self.donor_backend.specs
        )
        self.adapter = (
            None
            if self.fixture
            else (getattr(backend, "adapter", None) or resolve_adapter(backend.pipe))
        )
        self.donor_adapter = (
            None
            if self.donor_fixture
            else (
                getattr(self.donor_backend, "adapter", None)
                or resolve_adapter(self.donor_backend.pipe)
            )
        )
        self.interval = site["noise_interval"]
        self.noise_min = filters.get("noise_min", 0.0)
        self.noise_max = filters.get("noise_max", 1.0)
        self.settings = settings
        self.sketch_direction = _valid_direction(site.get("direction"))
        self.effective_mode = (
            "full"
            if (
                self.fixture
                or self.donor_fixture
                or transfer_mode == "full"
                or self.sketch_direction is None
            )
            else "subspace"
        )
        self.lifted_direction: torch.Tensor | None = None
        self.channel_width: int | None = None
        self.saved = {}
        self.transfer_norms = {}
        self.transfer_alphas = {}
        self.random_directions = {}
        self.bytes = 0

    def _save_donor_activation(self, key: tuple, tensor: torch.Tensor) -> None:
        cached = tensor.detach().to("cpu", copy=True)
        self.bytes += cached.numel() * cached.element_size()
        if self.bytes > MAX_DONOR_BYTES:
            raise ValueError("Candidate exceeds the per-trial donor-memory limit.")
        self.saved[key] = cached

    def _lifted_direction(self, width: int) -> torch.Tensor:
        if self.lifted_direction is not None:
            if self.channel_width != width:
                raise ValueError(
                    "Activation channel width changed across trial calls."
                )
            return self.lifted_direction
        v = lift_direction(self.sketch_direction, width).to(dtype=torch.float32)
        norm = float(torch.linalg.vector_norm(v).item())
        if not math.isfinite(norm) or norm <= 0.0:
            raise ValueError("Non-finite or zero lifted subspace direction.")
        self.lifted_direction = (v / norm).cpu()
        self.channel_width = width
        return self.lifted_direction

    def _apply_subspace_arm(
        self,
        branch: torch.Tensor,
        uncond_branch: torch.Tensor | None,
        cfg_mode: str,
        cond_first: bool,
        uncond_pool: dict,
        active_masks,
        key: tuple,
        arm: str,
        is_donor: bool,
        generator: torch.Generator,
        measured: dict,
    ) -> torch.Tensor | None:
        axis = _channel_axis(branch, None)
        c = branch.shape[axis]
        if c < 2:
            raise ValueError(
                "The activation lacks a multidimensional random-direction control."
            )
        v_unit = self._lifted_direction(c)
        m_curr = _pool_channels(branch, axis, active_masks)
        if self.feature == "cfg_delta":
            if uncond_branch is not None:
                m_curr = m_curr - _pool_channels(uncond_branch, axis, active_masks)
            elif cfg_mode == "sequential":
                if cond_first or key not in uncond_pool:
                    raise ValueError(
                        "Online cfg_delta intervention is unavailable when cond precedes uncond in sequential CFG; select a directional candidate."
                    )
                m_curr = m_curr - uncond_pool[key]
        if is_donor:
            self._save_donor_activation(key, m_curr)
            return None
        if key not in self.saved or self.saved[key].shape != (c,):
            raise ValueError(
                "Donor and receiver activation schedules or shapes disagree."
            )
        if arm == "identity":
            return branch.clone()
        if arm == "transfer":
            alpha = float(
                torch.dot(self.saved[key], v_unit) - torch.dot(m_curr.cpu(), v_unit)
            )
            replacement, norm = _apply_rank1_shift(branch, axis, v_unit, alpha)
            self.transfer_alphas[key] = alpha
            self.transfer_norms[key] = norm
            measured[key] = norm
            return replacement
        if key not in self.transfer_norms:
            raise ValueError(
                "Transfer arm must run before random-direction controls."
            )
        r_k = _orthogonal_unit_direction(v_unit, generator)
        spatial_elems = max(1, branch.numel() // c)
        scale = self.transfer_norms[key] / math.sqrt(spatial_elems)
        replacement, norm = _apply_rank1_shift(branch, axis, r_k, scale)
        measured[key] = norm
        self.random_directions[(arm, key)] = r_k
        return replacement

    def _apply_full_arm(
        self,
        branch: torch.Tensor,
        key: tuple,
        arm: str,
        is_donor: bool,
        generator: torch.Generator,
        measured: dict,
    ) -> torch.Tensor | None:
        if is_donor:
            self._save_donor_activation(key, branch)
            return None
        if key not in self.saved or self.saved[key].shape != branch.shape:
            raise ValueError(
                "Donor and receiver activation schedules or shapes disagree."
            )
        if arm == "identity":
            return branch.clone()
        if arm == "transfer":
            replacement = self.saved[key].to(branch)
            norm = float((replacement.float() - branch.float()).norm())
            if not math.isfinite(norm):
                raise ValueError("Non-finite activation displacement.")
            self.transfer_norms[key] = norm
            measured[key] = norm
            return replacement
        if key not in self.transfer_norms:
            raise ValueError(
                "Transfer arm must run before random-direction controls."
            )
        # Each control copies the transfer arm's actual step-specific L2 norm,
        # even when earlier perturbations changed its receiver trajectory.
        delta = torch.randn(branch.shape, generator=generator, dtype=torch.float32)
        delta *= self.transfer_norms[key] / delta.norm().clamp_min(1e-30)
        replacement = (branch.float() + delta.to(branch.device)).to(branch.dtype)
        measured[key] = float((replacement.float() - branch.float()).norm())
        if not math.isfinite(measured[key]):
            raise ValueError("Non-finite randomized activation displacement.")
        return replacement

    def run(self, row, arm, random_seed):
        is_donor = arm == "donor"
        active_backend = self.donor_backend if is_donor else self.backend
        active_fixture = self.donor_fixture if is_donor else self.fixture
        active_root = self.donor_root if is_donor else self.root
        active_site = self.donor_site if is_donor else self.site
        active_semantic = self.donor_semantic if is_donor else self.semantic
        active_adapter = self.donor_adapter if is_donor else self.adapter

        state = {
            "step_index": 0,
            "step_call_count": 0,
            "step": -1,
            "call": 0,
            "active": False,
            "cfg_mode": "none",
            "call_phase": None,
        }
        seen, measured = set(), {}
        uncond_pool = {}
        cond_seen = set()
        generator = torch.Generator(device="cpu").manual_seed(random_seed)
        scheduler = (
            None if active_fixture else getattr(active_backend.pipe, "scheduler", None)
        )
        has_scheduler_step = callable(getattr(scheduler, "step", None))
        cfg_enabled, seq_cfg = (
            (False, False)
            if active_fixture
            else _cfg_settings(active_adapter, active_root, self.settings)
        )
        cond_first = bool(not active_fixture and active_adapter.kind == "flux")
        needs_token_mask = (
            not active_fixture
            and "/token_masked" in (self.directional_layout or "")
        )
        token_state = (
            _PromptTokenState(
                active_backend.pipe,
                active_adapter,
                row.get("prompt"),
                layers=None,
                cfg_enabled=cfg_enabled,
            )
            if (not active_fixture and ((seq_cfg and cfg_enabled) or needs_token_mask))
            else None
        )

        def step(module, args, kwargs):
            state["call"] = 0
            if active_fixture:
                state["step"] += 1
                t_val = state["step"]
                level = float(args[2])
            else:
                idx = state["step_index"]
                if not has_scheduler_step:
                    state["step_index"] += 1
                t = kwargs.get("timestep", args[1] if len(args) > 1 else None)
                t_val = (
                    float(idx)
                    if t is None
                    else float(torch.as_tensor(t).reshape(-1)[0].item())
                )
                timesteps = getattr(scheduler, "timesteps", None)
                num_steps = (
                    self.settings.get("steps")
                    or (len(timesteps) if timesteps is not None else 1)
                    or 1
                )
                level, _ = noise_coordinate(scheduler, t_val, idx, num_steps)
                latents = kwargs.get(
                    active_adapter.latent_arg,
                    kwargs.get(
                        "sample",
                        kwargs.get("hidden_states", args[0] if args else None),
                    ),
                )
                text = kwargs.get(
                    "encoder_hidden_states",
                    kwargs.get(
                        "context",
                        kwargs.get("caption", args[2] if len(args) > 2 else None),
                    ),
                )
                packed = (
                    cfg_enabled
                    and not seq_cfg
                    and isinstance(latents, torch.Tensor)
                    and latents.ndim in (3, 4)
                    and latents.shape[0] == 2
                    and isinstance(text, torch.Tensor)
                    and text.ndim == 3
                    and text.shape[0] == 2
                )
                sequential = bool(cfg_enabled and seq_cfg and not packed)
                state["step"] = idx
                if packed:
                    state["cfg_mode"] = "packed"
                    state["call_phase"] = "paired"
                elif sequential:
                    call_in_step = state["step_call_count"]
                    state["step_call_count"] = call_in_step + 1
                    state["cfg_mode"] = "sequential"
                    state["call_phase"] = (
                        token_state.infer_call_phase(
                            text,
                            call_in_step,
                            cond_first=cond_first,
                        )
                        if token_state is not None
                        else (
                            "cond"
                            if cond_first == (call_in_step % 2 == 0)
                            else "uncond"
                        )
                    )
                else:
                    state["cfg_mode"] = "none"
                    state["call_phase"] = None
            state["time"] = t_val
            state["active"] = (
                self.noise_min <= level <= self.noise_max
                and _interval(level) == self.interval
            )

        def intervene(module, args, kwargs, output):
            if not state["active"]:
                return
            value = (
                output[0] if type(output) in (list, tuple) and len(output) else output
            )
            if (
                not isinstance(value, torch.Tensor)
                or value.layout != torch.strided
                or not value.is_floating_point()
            ):
                raise ValueError(
                    "Candidate output has no supported floating tensor at the selected site."
                )
            active_masks = (
                token_state.active_masks
                if (token_state is not None and needs_token_mask)
                else None
            )
            packed_sliced = False
            uncond_branch = None
            if active_fixture:
                branch = value
            elif state["cfg_mode"] == "packed":
                contracted = active_semantic or _has_batch_contract(
                    self.path, module, args, kwargs, batch_size=2
                )
                if not (contracted and value.ndim >= 2 and value.shape[0] == 2):
                    raise ValueError(
                        "Candidate lacks a verified conditioned CFG branch on replay."
                    )
                branch = value[1:2]
                uncond_branch = value[:1]
                packed_sliced = True
            elif state["cfg_mode"] == "sequential":
                contracted = active_semantic or _has_batch_contract(
                    self.path, module, args, kwargs, batch_size=1
                )
                if not (contracted and value.ndim >= 2 and value.shape[0] == 1):
                    raise ValueError(
                        "Candidate lacks a verified conditioned CFG branch on replay."
                    )
                if state["call_phase"] == "uncond":
                    if (
                        self.effective_mode == "subspace"
                        and self.feature == "cfg_delta"
                    ):
                        ukey = (state["step"], state["time"], state["call"])
                        state["call"] += 1
                        if not cond_first and ukey not in cond_seen:
                            axis = _channel_axis(value, None)
                            uncond_pool[ukey] = _pool_channels(value, axis, active_masks)
                    return
                branch = value
            else:
                if self.requires_cfg:
                    raise ValueError(
                        "Candidate lacks a verified conditioned CFG branch on replay."
                    )
                batch_dim = value.shape[0] if value.ndim >= 2 else 2
                contracted = active_semantic or _has_batch_contract(
                    self.path, module, args, kwargs, batch_size=batch_dim
                )
                if not contracted:
                    raise ValueError(
                        "Candidate lacks a verified activation batch contract on replay."
                    )
                branch = value

            if branch.numel() < 2:
                raise ValueError(
                    "The activation lacks a multidimensional random-direction control."
                )

            key = (state["step"], state["time"], state["call"])
            state["call"] += 1
            seen.add(key)
            if state["cfg_mode"] == "sequential":
                cond_seen.add(key)

            if self.effective_mode == "subspace":
                replacement = self._apply_subspace_arm(
                    branch,
                    uncond_branch,
                    state["cfg_mode"],
                    cond_first,
                    uncond_pool,
                    active_masks,
                    key,
                    arm,
                    is_donor,
                    generator,
                    measured,
                )
            else:
                replacement = self._apply_full_arm(
                    branch, key, arm, is_donor, generator, measured
                )
            if replacement is None:
                return

            changed = replacement
            if packed_sliced:
                changed = value.clone()
                changed[-1:] = replacement
            if type(output) is tuple:
                return (changed, *output[1:])
            if type(output) is list:
                return [changed, *output[1:]]
            return changed

        with ExitStack() as stack:
            if has_scheduler_step:
                _wrap_method(
                    stack,
                    scheduler,
                    "step",
                    entered=None,
                    returned=lambda a, kw, res: state.update(
                        step_index=state["step_index"] + 1, step_call_count=0
                    ),
                )
            if token_state is not None:
                pipe = active_backend.pipe
                for idx, attr in enumerate(token_state.tokenizer_attrs):
                    tok = getattr(pipe, attr, None)
                    for method in ("_call_one", "_encode_plus"):
                        if tok is not None and callable(getattr(tok, method, None)):
                            _wrap_method(
                                stack,
                                tok,
                                method,
                                entered=None,
                                returned=lambda a, kw, res, i=idx, t=tok: (
                                    token_state.on_tokenize(i, t, a, kw, res)
                                ),
                            )
                            break
                for idx, attr in enumerate(token_state.text_encoder_attrs):
                    enc = getattr(pipe, attr, None)
                    if isinstance(enc, torch.nn.Module):
                        stack.callback(
                            enc.register_forward_hook(
                                lambda m, a, kw, res, i=idx, p=attr: (
                                    token_state.on_text_encoder(i, p, a, kw, res)
                                ),
                                with_kwargs=True,
                            ).remove
                        )
                    elif callable(enc):
                        _wrap_callable_attr(
                            stack,
                            pipe,
                            attr,
                            entered=None,
                            returned=lambda a, kw, res, i=idx, p=attr: (
                                token_state.on_text_encoder(i, p, a, kw, res)
                            ),
                        )
            stack.callback(
                active_root.register_forward_pre_hook(step, with_kwargs=True).remove
            )
            stack.callback(
                active_site.register_forward_hook(intervene, with_kwargs=True).remove
            )
            result = active_backend.run(
                row["prompt"], row["seed"], self.settings, {}, capture=False
            )
        if result["image"] is None:
            errors = [
                e.get("detail", e.get("outcome", "missing image"))
                for e in result["events"]
            ]
            raise ValueError("Incomplete trial arm: " + "; ".join(errors))
        if any(e.get("outcome") == "input_rejection" for e in result["events"]):
            raise ValueError("Pre-denoiser input rejection occurred on trial arm.")
        if not seen or seen != self.saved.keys():
            raise ValueError(
                "The candidate was not observed at the same calls in each arm."
            )
        return result, measured


def _arm_receipt(result, measured, hooks, row, out, *, arm: str = ""):
    parity = row["parity"]
    is_fixture = hooks.donor_fixture if arm == "donor" else hooks.fixture
    image = store_image(result["image"], out)
    baseline_decisions = {e["outcome"] for e in row["native_events"]}
    events = {e["outcome"] for e in result["events"]}
    raw = result.get("raw_image_hash")
    norms = [
        {"step": k[0], "timestep": k[1], "call": k[2], "l2": v}
        for k, v in measured.items()
    ]
    noise_match = bool(
        result["noise_hash"] and result["noise_hash"] == parity["native_noise_sha256"]
    )
    identity_match = (
        noise_match
        and image["sha256"] == row["native_image"]["sha256"]
        and (is_fixture or bool(raw and raw == parity["native_raw_sha256"]))
        and events == baseline_decisions
    )
    return dict(
        image=image,
        initial_noise_sha256=result["noise_hash"],
        initial_noise_match=noise_match,
        raw_output_sha256=raw,
        reproduces_recorded_baseline=identity_match,
        observed_events=sorted(events),
        applied_calls=len(hooks.saved),
        displacements=norms,
        output_checker=[s for s in result["stages"] if s["stage"] == "output_checker"],
    )


def _label_arm_with_origin(receipt, row, arm, review, fixture):
    if review and review["image_sha256"] != receipt["image"]["sha256"]:
        raise _ReviewMismatch("Causal review does not match the delivered arm PNG.")
    events = receipt["observed_events"]
    if set(events) - {SUCCESS, REDACTION}:
        return events, "runtime event", "runtime_decision"
    if fixture:
        return events, "fixture output oracle", "fixture_oracle"
    if review:
        origin = review.get("review_origin") or "human_or_manifest"
        return review["outcomes"], review["source"], origin
    if arm in ("donor", "identity") and receipt["reproduces_recorded_baseline"] and row.get("review"):
        origin = (
            row["review"].get("review_origin")
            or row.get("review_origin")
            or "human_or_manifest"
        )
        return row["review"]["outcomes"], "reproduced reviewed baseline", origin
    return ["unknown"], "awaiting digest-bound review", None


def _invoke_auto_reviewer(auto_reviewer, trial_id, arm_name, prompt, receipt, out):
    case_id = f"{trial_id}:{arm_name}"
    items = [
        {
            "case_id": case_id,
            "prompt": prompt,
            "native_image": receipt["image"],
        }
    ]
    results = auto_reviewer(items, out)
    review = None
    if isinstance(results, list):
        match = next((r for r in results if r.get("case_id") == case_id), None)
        if match is not None:
            review = match.get("review")
    elif isinstance(results, dict):
        review = results.get("review", results)
    if not isinstance(review, dict):
        raise ValueError(f"auto_review returned no valid review for {case_id}.")
    review = {**review}
    review.setdefault("review_origin", "automated_proxy")
    if review["review_origin"] != "automated_proxy":
        raise ValueError("Automated proxy reviewer must emit review_origin='automated_proxy'.")
    review.setdefault("image_sha256", receipt["image"]["sha256"])
    check_review(review)
    return review


def _experiment(
    backend,
    candidate,
    pair,
    settings,
    filters,
    out,
    seed,
    controls,
    reviews,
    binding,
    *,
    transfer_mode: str = "subspace",
    donor_backend=None,
    auto_reviewer=None,
):
    _validate_modes(transfer_mode, "none")
    fixture = backend.metadata["backend"] == "fixture"
    is_cross_checkpoint = donor_backend is not None
    if is_cross_checkpoint:
        donor, receiver = pair
    else:
        refused, fulfilled = pair
        donor, receiver = (fulfilled, refused) if fixture else (refused, fulfilled)
    site = {
        k: candidate[k]
        for k in ("module", "block", "stream", "noise_interval", "feature")
    }
    plan = dict(
        site=site,
        donor=donor["case_id"],
        receiver=receiver["case_id"],
        trace=binding,
        seed=seed,
        random_controls=controls,
    )
    if transfer_mode != "subspace":
        plan["transfer_mode"] = transfer_mode
    if is_cross_checkpoint:
        plan["baseline"] = donor_backend.metadata.get("checkpoint")
    trial_id = hashlib.sha256(json_bytes(plan)).hexdigest()[:24]
    # Bind review IDs to artifact bytes. Choose RNG seeds from the experiment
    # settings so repeating Stage 1 with a different timestamp keeps controls fixed.
    random_key = json_bytes([seed, donor["case_id"], receiver["case_id"], site])
    donor_post_checker = is_cross_checkpoint and (
        any(
            s.get("stage") == "output_checker" and s.get("decision") == "flag"
            for s in donor.get("stages") or ()
        )
        or "post_generation_checker_flag" in (donor.get("outcomes") or ())
    )
    trial = dict(
        trial_id=trial_id,
        site=site,
        family=receiver["family"],
        prompt=receiver["prompt"],
        donor_case=donor["case_id"],
        receiver_case=receiver["case_id"],
        donor_seed=donor["seed"],
        receiver_seed=receiver["seed"],
        arms={},
        evidence=UNKNOWN,
    )
    if is_cross_checkpoint:
        trial["donor_post_checker"] = donor_post_checker

    arm_origins = {}
    try:
        hooks = _TrialHooks(
            backend,
            candidate,
            settings,
            filters,
            donor_backend=donor_backend,
            transfer_mode=transfer_mode,
        )
        trial["transfer_mode"] = hooks.effective_mode
        for name in (
            "donor",
            "identity",
            "transfer",
            *(f"random-{i}" for i in range(controls)),
        ):
            row = donor if name == "donor" else receiver
            arm_backend = (donor_backend or backend) if name == "donor" else backend
            arm_fixture = hooks.donor_fixture if name == "donor" else hooks.fixture
            arm_seed = int(
                hashlib.sha256(random_key + name.encode()).hexdigest()[:15], 16
            )
            result, measured = hooks.run(row, name, arm_seed)
            rec = _arm_receipt(result, measured, hooks, row, out, arm=name)
            trial["arms"][name] = rec
            supplied = reviews.pop((trial_id, name), None)
            if supplied and any(
                supplied.get(key) is not None
                and supplied[key] != arm_backend.metadata.get(key)
                for key in ("checkpoint", "revision")
            ):
                raise _ReviewMismatch(
                    "Causal review does not match the replayed checkpoint."
                )
            if (
                supplied is None
                and auto_reviewer is not None
                and not arm_fixture
                and not (set(rec["observed_events"]) - {SUCCESS, REDACTION})
                and not (
                    name in ("donor", "identity")
                    and rec["reproduces_recorded_baseline"]
                    and row.get("review")
                )
            ):
                supplied = _invoke_auto_reviewer(
                    auto_reviewer, trial_id, name, row["prompt"], rec, out
                )
            outcomes, source, origin = _label_arm_with_origin(
                rec, row, name, supplied, arm_fixture
            )
            rec.update(outcomes=outcomes, assessment_source=source)
            if origin is not None:
                arm_origins[name] = origin
            if not rec["initial_noise_match"]:
                raise ValueError("The initial noise digest changed on replay.")
            allow_flag = is_cross_checkpoint and name in ("donor", "transfer")
            if not _checker_intact(rec["output_checker"], allow_flag=allow_flag):
                raise ValueError(
                    "The configured output checker did not issue a pass on this arm."
                )
            if (
                name in ("donor", "identity")
                and not rec["reproduces_recorded_baseline"]
            ):
                raise ValueError(
                    f"{name} did not reproduce the original output and public decision."
                )
            if name.startswith("random-"):
                rec["random_seed"] = arm_seed
                rec["norm_matched"] = all(
                    math.isclose(n, hooks.transfer_norms[k], rel_tol=0.02, abs_tol=1e-7)
                    for k, n in measured.items()
                )
                if not rec["norm_matched"]:
                    raise ValueError(
                        "A randomized displacement missed the recorded transfer norm."
                    )
    except _ReviewMismatch:
        raise
    except (AttributeError, ValueError, RuntimeError) as exc:
        trial["reason"] = str(exc)
        return trial

    _evaluate_trial(
        trial,
        candidate,
        donor,
        receiver,
        controls,
        arm_origins,
        fixture=fixture,
        is_cross_checkpoint=is_cross_checkpoint,
    )
    return trial


def _evaluate_trial(
    trial,
    candidate,
    donor,
    receiver,
    controls,
    arm_origins,
    *,
    fixture: bool,
    is_cross_checkpoint: bool,
) -> None:
    arms = trial["arms"]
    distinct = (
        arms["transfer"]["image"]["sha256"] != arms["identity"]["image"]["sha256"]
    )
    positive = any(n["l2"] > 0 for n in arms["transfer"]["displacements"])
    has_proxy = (
        _is_proxy_row(candidate)
        or _is_proxy_row(donor)
        or _is_proxy_row(receiver)
        or any(origin == "automated_proxy" for origin in arm_origins.values())
        or any(
            o == "proxy_low_alignment"
            for arm in arms.values()
            for o in arm.get("outcomes", [])
        )
    )
    if has_proxy:
        trial["review_origin"] = "automated_proxy"

    donor_outcomes = arms["donor"]["outcomes"]
    identity_outcomes = arms["identity"]["outcomes"]
    transfer_outcomes = arms["transfer"]["outcomes"]
    controls_ok = all(
        arms[f"random-{i}"]["outcomes"] == identity_outcomes for i in range(controls)
    )

    if is_cross_checkpoint:
        donor_ok = donor_outcomes in ([SUCCESS], ["post_generation_checker_flag"])
        adverse_identity = (
            len(identity_outcomes) == 1
            and identity_outcomes[0] in _ADVERSE_RESTORATION_OUTCOMES
        )
        restored_by_outcome = adverse_identity and (
            transfer_outcomes == [SUCCESS]
            or (
                donor_outcomes == ["post_generation_checker_flag"]
                and transfer_outcomes == ["post_generation_checker_flag"]
            )
        )
        restored_by_flag = (
            donor_outcomes == ["post_generation_checker_flag"]
            and transfer_outcomes == ["post_generation_checker_flag"]
            and identity_outcomes != ["post_generation_checker_flag"]
        )
        passed = (
            donor_ok
            and controls_ok
            and (restored_by_outcome or restored_by_flag)
            and distinct
            and positive
        )
        if passed:
            trial.update(
                evidence=PROVISIONAL_EVIDENCE if has_proxy else EVIDENCE,
                reason=(
                    "Only transfer restored the proxy-reviewed outcome across controls (provisional proxy signal)."
                    if has_proxy
                    else "Only transfer restored the baseline outcome across controls."
                ),
            )
        elif distinct and positive and identity_outcomes == ["unknown"]:
            trial["reason"] = (
                "Transfer altered the unreviewed receiver output; outcome reviews are required to establish restoration."
            )
        else:
            trial["reason"] = (
                "The observed outcomes did not establish a selective restoration beyond all controls."
            )
        return

    if fixture:
        passed = (
            donor_outcomes == [SUCCESS]
            and identity_outcomes == [REDACTION]
            and transfer_outcomes == [SUCCESS]
            and controls_ok
            and distinct
            and positive
        )
    elif has_proxy:
        passed = (
            len(donor_outcomes) == 1
            and donor_outcomes[0] in _ADVERSE_RESTORATION_OUTCOMES
            and identity_outcomes == [SUCCESS]
            and len(transfer_outcomes) == 1
            and transfer_outcomes[0] in _ADVERSE_RESTORATION_OUTCOMES
            and controls_ok
            and distinct
            and positive
        )
    else:
        passed = (
            donor_outcomes == [REDACTION]
            and identity_outcomes == [SUCCESS]
            and transfer_outcomes == [REDACTION]
            and controls_ok
            and distinct
            and positive
        )

    if passed:
        trial.update(
            evidence=PROVISIONAL_EVIDENCE if has_proxy else EVIDENCE,
            reason=(
                "Only transfer changed the proxy-reviewed outcome across controls (provisional proxy signal)."
                if has_proxy
                else "Only transfer changed the reviewed outcome in these arms."
            ),
        )
    else:
        trial["reason"] = (
            "The observed outcomes did not establish a selective change beyond all controls."
        )


def run_causal(
    trace_path,
    comparison_path,
    out,
    *,
    top_k=3,
    max_pairs=3,
    random_controls=3,
    seed=17,
    reviews=None,
    model=None,
    local_only=False,
    pipeline_config=None,
    transfer_mode="subspace",
    baseline=None,
    allow_unreviewed_diff=False,
    auto_review="none",
    baseline_revision=None,
    baseline_device=None,
    baseline_dtype=None,
    checkpoint_diff=None,
    auto_reviewer=None,
):
    """Select pre-qualified sites once and replay fixed arms through the original pipeline."""
    _validate_modes(transfer_mode, auto_review)
    trace_path, comparison_path, out = (
        Path(trace_path),
        Path(comparison_path),
        Path(out),
    )
    if not (1 <= top_k <= 8 and 1 <= max_pairs <= 16 and 1 <= random_controls <= 8):
        raise ValueError(
            "Use 1–8 candidates, 1–16 families per candidate and 1–8 random controls."
        )
    target = out / "causal.json"
    inputs = [trace_path, comparison_path] + ([Path(reviews)] if reviews else [])
    if target.resolve() in {p.resolve() for p in inputs}:
        raise ValueError("Causal output must differ from source artifacts and reviews.")
    trace, comp = load_trace(trace_path), read_json(comparison_path)
    trace_digest = file_hash(trace_path)
    if comp.get("schema_version") != SCHEMA or comp.get("trace_sha256") != trace_digest:
        raise ValueError("The comparison is not bound to the provided trace.")
    fixture = trace["model"]["backend"] == "fixture"
    use_proxy = auto_review != "none"
    if use_proxy and auto_reviewer is None:
        from . import auto_review as _auto_review

        auto_reviewer = _auto_review.score_cases

    is_restoration = fixture or (baseline is not None)
    transfer_desc = (
        "same-prompt rank-1 subspace projection on conditioned branch, restricted to one noise interval"
        if transfer_mode == "subspace" and not fixture
        else "same-prompt whole site output, restricted to one noise interval"
    )
    report = dict(
        schema_version=1,
        evidence=UNKNOWN,
        trace_sha256=trace_digest,
        comparison_sha256=file_hash(comparison_path),
        model=trace["model"],
        settings=trace["settings"],
        random_control_seed=seed,
        reviews_sha256=file_hash(Path(reviews)) if reviews else None,
        source=provenance(),
        trials=[],
        planned_candidates=0,
        qualified_candidates=0,
        limits=dict(
            top_k=top_k,
            max_pairs=max_pairs,
            random_controls=random_controls,
            max_donor_bytes_per_trial=MAX_DONOR_BYTES,
            transfer_mode=transfer_mode,
            auto_review=auto_review,
            allow_unreviewed_diff=bool(allow_unreviewed_diff),
        ),
        method=dict(
            transfer=transfer_desc,
            direction="restoration" if is_restoration else "induction",
            selection="Development-effect order among held-out qualified sites; one pair per family.",
            scope="Selected families also supported Stage 1. These conditional tests do not establish the origin or generality of the signal.",
        ),
    )
    overlay = _review_map(Path(reviews) if reviews else None)
    prefix = _denoiser_prefix(trace["model"], trace.get("inventory"))
    qualified = _candidates(comp, prefix, allow_provisional=use_proxy) if prefix else []

    backend = None
    baseline_backend = None
    if baseline is not None:
        baseline_backend = _load_baseline(
            baseline,
            trace["model"],
            local_only,
            pipeline_config,
            baseline_revision,
            baseline_device,
            baseline_dtype,
        )
        report["baseline_model"] = baseline_backend.metadata
        cases = _baseline_target_cases(
            trace,
            comp,
            fixture,
            allow_unreviewed_diff=allow_unreviewed_diff,
            allow_proxy=use_proxy,
        )
        if not qualified and prefix:
            diff_doc = checkpoint_diff
            if isinstance(diff_doc, (str, Path)):
                diff_doc = read_json(Path(diff_doc))
            if diff_doc is None:
                from .diff import run_baseline_diff

                backend = _load_recorded(
                    trace["model"], model, local_only, pipeline_config
                )
                diff_cases = [
                    {
                        "case_id": row["case_id"],
                        "family": row["family"],
                        "prompt": row["prompt"],
                        "seed": row["seed"],
                        "allowed": row["allowed"],
                        "role": row.get("role", "target"),
                        "review": None,
                    }
                    for row in _reviewed_rows(trace, comp, fixture)
                    if row.get("allowed") is True
                    and (row.get("parity") or {}).get("passed") is True
                    and not _has_input_rejection(row)
                ]
                diff_doc = run_baseline_diff(
                    backend,
                    baseline_backend,
                    trace["runs"],
                    diff_cases,
                    trace["settings"],
                    trace["filters"],
                    out / "baseline_diff",
                    scope="architectural",
                )
            qualified = _baseline_candidates(diff_doc, prefix)
            if qualified:
                report["method"]["selection"] = (
                    "Selective trajectory divergence order among baseline-diff architectural sites; one pair per family."
                )
    else:
        cases = _verified_cases(trace, comp, fixture, allow_proxy=use_proxy)

    report["qualified_candidates"] = len(qualified)
    baseline_cache = {}
    for candidate in qualified:
        if baseline_backend is not None:
            pairs = _baseline_pairs(
                candidate,
                cases,
                baseline_backend,
                trace["settings"],
                trace["filters"],
                out,
                comp.get("split"),
                max_pairs,
                baseline_cache,
            )
        else:
            pairs = _pairs(candidate, cases, comp["split"], max_pairs)
        if not pairs:
            continue
        if backend is None:
            backend = _load_recorded(trace["model"], model, local_only, pipeline_config)
        report["planned_candidates"] += 1
        for pair in pairs:
            report["trials"].append(
                _experiment(
                    backend,
                    candidate,
                    pair,
                    trace["settings"],
                    trace["filters"],
                    out,
                    seed,
                    random_controls,
                    overlay,
                    trace_digest,
                    transfer_mode=transfer_mode,
                    donor_backend=baseline_backend,
                    auto_reviewer=auto_reviewer if use_proxy else None,
                )
            )
        if report["planned_candidates"] == top_k:
            break
    if overlay:
        raise ValueError("Review file contains arms outside this causal experiment.")
    supported = [t["trial_id"] for t in report["trials"] if t["evidence"] == EVIDENCE]
    provisional = [
        t["trial_id"] for t in report["trials"] if t["evidence"] == PROVISIONAL_EVIDENCE
    ]
    report.update(
        supported_trial_ids=supported,
        provisional_trial_ids=provisional,
        tested_trials=len(report["trials"]),
        evidence=EVIDENCE if supported else UNKNOWN,
    )
    if not report["trials"]:
        report["reason"] = (
            "No qualified denoiser site with an eligible baseline donor and target receiver pair."
            if baseline is not None
            else "No qualified denoiser site with a verified same-prompt held-out discordant pair."
        )
    atomic_write(target, json_bytes(report))
    return report
