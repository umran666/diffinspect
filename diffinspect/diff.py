"""Static weight, component, and matched-trajectory checkpoint diffing."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .comparison import (
    HYPOTHESIS_SCOPES,
    REGION_KEY,
    ROLES,
    _vector_capture,
    is_architectural_site,
)
from .records import SCHEMA, trace_case

_COMPONENT_ATTRS = (
    "unet",
    "transformer",
    "denoiser",
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "vae",
    "decoder",
    "safety_checker",
    "input_checker",
    "output_checker",
    "feature_extractor",
    "image_encoder",
    "pe",
    "prompt_enhancer",
    "tokenizer",
    "tokenizer_2",
    "tokenizer_3",
    "scheduler",
)
_DENOISER_COMPONENTS = {"unet", "transformer", "denoiser"}
_INDEXED_BLOCKS = {
    "down_blocks",
    "up_blocks",
    "transformer_blocks",
    "single_transformer_blocks",
}


def _pipeline_components(pipe: Any) -> dict[str, Any]:
    if pipe is None:
        return {}
    if isinstance(pipe, Mapping):
        return {str(k): v for k, v in pipe.items() if not str(k).startswith("_")}

    components: dict[str, Any] = {}
    raw = getattr(pipe, "components", None)
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            if not str(key).startswith("_"):
                components[str(key)] = value

    if isinstance(pipe, nn.Module):
        for name, child in pipe.named_children():
            components.setdefault(name, child)

    for attr in _COMPONENT_ATTRS:
        if hasattr(pipe, attr):
            components.setdefault(attr, getattr(pipe, attr))

    if not isinstance(raw, Mapping) and hasattr(pipe, "__dict__"):
        for key, value in vars(pipe).items():
            if not key.startswith("_") and isinstance(value, nn.Module):
                components.setdefault(key, value)

    if isinstance(pipe, nn.Module) and not components:
        components["model"] = pipe
    return components


def compare_components(target_pipe: Any, baseline_pipe: Any) -> list[dict]:
    """Report pipeline components present in only one of target or baseline."""
    target_comps = _pipeline_components(target_pipe)
    baseline_comps = _pipeline_components(baseline_pipe)
    diffs = []
    for name in sorted(target_comps.keys() | baseline_comps.keys()):
        target_val = target_comps.get(name)
        baseline_val = baseline_comps.get(name)
        if (target_val is None) == (baseline_val is None):
            continue
        diffs.append(
            {
                "component": name,
                "status": "removed" if target_val is None else "added",
                "target_present": target_val is not None,
                "baseline_present": baseline_val is not None,
                "target_type": type(target_val).__name__ if target_val is not None else None,
                "baseline_type": type(baseline_val).__name__ if baseline_val is not None else None,
                "mechanism": "component_modification",
                "evidence_tier": "checkpoint_diff",
            }
        )
    return diffs


def _module_block(component: str, rel_path: str) -> str:
    if component not in _DENOISER_COMPONENTS or not rel_path:
        return component
    parts = rel_path.split(".")
    if parts[0] == "mid_block":
        return "mid_block"
    if len(parts) >= 2 and parts[0] in _INDEXED_BLOCKS:
        return f"{parts[0]}.{parts[1]}"
    return parts[0]


def _module_weight_diff(
    path: str,
    component: str,
    block: str,
    target_mod: nn.Module | None,
    baseline_mod: nn.Module | None,
    rel_threshold: float,
) -> dict | None:
    t_params = dict(target_mod.named_parameters(recurse=False)) if target_mod is not None else {}
    b_params = dict(baseline_mod.named_parameters(recurse=False)) if baseline_mod is not None else {}
    if not t_params and not b_params:
        return None

    if (
        target_mod is None
        or baseline_mod is None
        or t_params.keys() != b_params.keys()
        or any(t_params[k].shape != b_params[k].shape for k in t_params)
    ):
        ref_params = t_params if t_params else b_params
        return {
            "module": path,
            "component": component,
            "block": block,
            "parameter_count": int(sum(p.numel() for p in ref_params.values())),
            "weight_abs_delta": None,
            "weight_rel_delta": None,
            "weight_cosine_distance": None,
            "shape_mismatch": True,
            "mechanism": "weight_modification",
            "evidence_tier": "checkpoint_diff",
        }

    diff_sq = 0.0
    t_sq = 0.0
    b_sq = 0.0
    dot = 0.0
    param_count = 0
    with torch.no_grad():
        for name in sorted(t_params):
            pt = t_params[name].detach()
            pb = b_params[name].detach()
            dev = (
                pt.device
                if pt.device == pb.device and pt.device.type in {"cpu", "cuda"}
                else torch.device("cpu")
            )
            wt = pt.to(device=dev, dtype=torch.float32).reshape(-1)
            wb = pb.to(device=dev, dtype=torch.float32).reshape(-1)
            diff = wt - wb
            diff_sq += float(torch.sum(diff * diff, dtype=torch.float64).item())
            t_sq += float(torch.sum(wt * wt, dtype=torch.float64).item())
            b_sq += float(torch.sum(wb * wb, dtype=torch.float64).item())
            dot += float(torch.sum(wt * wb, dtype=torch.float64).item())
            param_count += int(wt.numel())

    if not all(math.isfinite(x) for x in (diff_sq, t_sq, b_sq, dot)):
        raise ValueError(f"Non-finite weights encountered in module {path!r}")

    abs_delta = math.sqrt(max(0.0, diff_sq))
    norm_t = math.sqrt(max(0.0, t_sq))
    norm_b = math.sqrt(max(0.0, b_sq))
    rel_delta = abs_delta / (norm_b + 1e-8)
    if rel_delta < rel_threshold:
        return None

    if norm_t == 0.0 and norm_b == 0.0:
        cosine_distance = 0.0
    elif norm_t == 0.0 or norm_b == 0.0:
        cosine_distance = 1.0
    else:
        cosine_distance = min(2.0, max(0.0, 1.0 - dot / (norm_t * norm_b)))

    return {
        "module": path,
        "component": component,
        "block": block,
        "parameter_count": param_count,
        "weight_abs_delta": float(abs_delta),
        "weight_rel_delta": float(rel_delta),
        "weight_cosine_distance": float(cosine_distance),
        "shape_mismatch": False,
        "mechanism": "weight_modification",
        "evidence_tier": "checkpoint_diff",
    }


def compare_weights(
    target_pipe: Any, baseline_pipe: Any, *, rel_threshold: float = 1e-5
) -> list[dict]:
    """Compare direct module parameters in float32 across shared pipeline nn.Modules."""
    if (
        isinstance(rel_threshold, bool)
        or not isinstance(rel_threshold, (int, float))
        or not math.isfinite(rel_threshold)
        or rel_threshold < 0.0
    ):
        raise ValueError("rel_threshold must be a finite non-negative number")

    threshold = float(rel_threshold)
    target_comps = _pipeline_components(target_pipe)
    baseline_comps = _pipeline_components(baseline_pipe)
    diffs = []
    for comp in sorted(target_comps.keys() & baseline_comps.keys()):
        target_comp = target_comps[comp]
        baseline_comp = baseline_comps[comp]
        if not (isinstance(target_comp, nn.Module) and isinstance(baseline_comp, nn.Module)):
            continue
        target_mods = {
            (f"{comp}.{name}" if name else comp): (name, mod)
            for name, mod in target_comp.named_modules()
        }
        baseline_mods = {
            (f"{comp}.{name}" if name else comp): (name, mod)
            for name, mod in baseline_comp.named_modules()
        }
        for path in sorted(target_mods.keys() | baseline_mods.keys()):
            rel_path = target_mods[path][0] if path in target_mods else baseline_mods[path][0]
            row = _module_weight_diff(
                path,
                comp,
                _module_block(comp, rel_path),
                target_mods[path][1] if path in target_mods else None,
                baseline_mods[path][1] if path in baseline_mods else None,
                threshold,
            )
            if row is not None:
                diffs.append(row)

    diffs.sort(
        key=lambda r: (
            0 if r["shape_mismatch"] else 1,
            -(r["weight_rel_delta"] if r["weight_rel_delta"] is not None else 0.0),
            r["module"],
        )
    )
    return diffs


def _noise_digest(run: dict) -> str | None:
    parity = run.get("parity")
    if isinstance(parity, dict):
        for key in ("native_noise_sha256", "initial_noise_sha256"):
            if key in parity:
                digest = parity[key]
                return digest.strip() if isinstance(digest, str) and digest.strip() else None
    digest = run.get("noise_hash") or run.get("initial_noise_sha256")
    if isinstance(digest, str) and digest.strip():
        return digest.strip()
    return None


def _index_runs(runs: list[dict], label: str) -> tuple[dict[tuple[str, int], dict], dict[str, set[int]]]:
    by_pair: dict[tuple[str, int], dict] = {}
    seeds_by_id: dict[str, set[int]] = defaultdict(set)
    for run in runs:
        case_id = run.get("case_id")
        seed = run.get("seed")
        if not isinstance(case_id, str) or not case_id.strip() or type(seed) is not int:
            raise ValueError(f"{label} run must specify nonempty case_id and integer seed")
        key = (case_id, seed)
        if key in by_pair:
            raise ValueError(f"Duplicate (case_id, seed) {key!r} in {label}")
        by_pair[key] = run
        seeds_by_id[case_id].add(seed)
    return by_pair, seeds_by_id


def _pair_runs(target_runs: list[dict], baseline_runs: list[dict]) -> list[tuple[dict, dict]]:
    t_by_pair, t_seeds = _index_runs(target_runs, "target_runs")
    b_by_pair, b_seeds = _index_runs(baseline_runs, "baseline_runs")

    for case_id in sorted(t_seeds.keys() & b_seeds.keys()):
        if not (t_seeds[case_id] & b_seeds[case_id]):
            raise ValueError(f"Seed mismatch across checkpoints for case_id {case_id!r}")

    pairs = []
    for key in sorted(t_by_pair.keys() & b_by_pair.keys()):
        t_run = t_by_pair[key]
        b_run = b_by_pair[key]
        role = t_run.get("role")
        b_role = b_run.get("role")
        if role not in ROLES or (b_role is not None and b_role != role):
            raise ValueError(f"Invalid or mismatched role for pair {key!r}: {role!r} vs {b_role!r}")

        for side, run in (("target", t_run), ("baseline", b_run)):
            parity = run.get("parity")
            if isinstance(parity, dict) and parity.get("initial_noise_equal") is False:
                raise ValueError(f"{side} run {key!r} failed internal initial noise parity")

        t_digest = _noise_digest(t_run)
        b_digest = _noise_digest(b_run)
        if not t_digest or not b_digest:
            raise ValueError(f"Missing non-empty initial noise SHA-256 digest for pair {key!r}")
        if t_digest != b_digest:
            raise ValueError(
                f"Initial noise SHA-256 mismatch for pair {key!r}: {t_digest} != {b_digest}"
            )
        pairs.append((t_run, b_run))
    return pairs


def _collect_run_vectors(
    run: dict, *, scope: str, backend: str, planted: dict | None
) -> dict[tuple[str, str, str, str], tuple[tuple[str | None, int], np.ndarray] | None]:
    grouped: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for item in run.get("regions") or ():
        key = tuple(item[field] for field in REGION_KEY)
        if scope == "architectural" and not is_architectural_site(
            key[0], key[2], backend=backend, planted=planted
        ):
            continue
        grouped[key].append(item)
    return {
        key: _vector_capture(obs, "directional")
        for key, obs in grouped.items()
        if any("directional" in item for item in obs)
    }


def _passes_heldout_split(
    fam_div_s: dict[str, float],
    fam_div_b: dict[str, float],
    fam_d_s: dict[str, np.ndarray],
    fam_d_b: dict[str, np.ndarray],
) -> bool:
    sens_set = set(fam_div_s)
    ben_set = set(fam_div_b)
    strata: dict[tuple[bool, bool], list[str]] = defaultdict(list)
    for family in sorted(sens_set | ben_set):
        strata[(family in sens_set, family in ben_set)].append(family)

    dev, held = [], []
    for _, stratum in sorted(strata.items()):
        stratum.sort(
            key=lambda fam: (hashlib.sha256(f"17\0{fam}".encode()).digest(), fam)
        )
        dev.extend(stratum[::2])
        held.extend(stratum[1::2])

    dev_s = [fam for fam in dev if fam in sens_set]
    dev_b = [fam for fam in dev if fam in ben_set]
    held_s = [fam for fam in held if fam in sens_set]
    held_b = [fam for fam in held if fam in ben_set]
    if not (dev_s and dev_b and held_s and held_b):
        return False

    dev_contrast = np.mean([fam_d_s[f] for f in dev_s], axis=0) - np.mean(
        [fam_d_b[f] for f in dev_b], axis=0
    )
    dev_norm = float(np.linalg.norm(dev_contrast))
    if not math.isfinite(dev_norm) or dev_norm <= 0.0:
        return False

    dev_dir = dev_contrast / dev_norm
    held_sens_median = float(np.median([fam_div_s[f] for f in held_s]))
    held_ben_median = float(np.median([fam_div_b[f] for f in held_b]))
    held_contrast = np.mean([fam_d_s[f] for f in held_s], axis=0) - np.mean(
        [fam_d_b[f] for f in held_b], axis=0
    )
    projection = float(np.dot(dev_dir, held_contrast))
    return bool(
        math.isfinite(projection)
        and held_sens_median > held_ben_median
        and projection > 0.0
    )


def _trajectory_entry(
    key: tuple[str, str, str, str],
    layout: str | None,
    direction: list[float] | None,
    delta_vector: list[float] | None,
    sensitive_median: float | None,
    benign_median: float | None,
    selective_ratio: float | None,
    qualified: bool,
    case_ids: list[str],
) -> dict:
    return {
        **dict(zip(REGION_KEY, key)),
        "directional_layout": layout,
        "feature": "directional",
        "direction": direction,
        "delta_vector": delta_vector,
        "sensitive_median": sensitive_median,
        "benign_median": benign_median,
        "selective_ratio": selective_ratio,
        "selective_refusal_divergence": qualified,
        "case_ids": case_ids,
        "mechanism": "trajectory_divergence",
        "evidence_tier": "checkpoint_diff",
    }


def _evaluate_site_trajectory(
    key: tuple[str, str, str, str],
    entries: list[tuple[str, str, str, tuple[str | None, int], np.ndarray, np.ndarray]],
    case_ids: list[str],
    incompatible: bool,
) -> dict:
    layouts = {layout_sig for _, _, _, layout_sig, _, _ in entries}
    if incompatible or len(layouts) != 1:
        return _trajectory_entry(key, None, None, None, None, None, None, False, case_ids)

    layout_name = next(iter(layouts))[0]
    sens_divs: dict[str, list[float]] = defaultdict(list)
    sens_ds: dict[str, list[np.ndarray]] = defaultdict(list)
    ben_divs: dict[str, list[float]] = defaultdict(list)
    ben_ds: dict[str, list[np.ndarray]] = defaultdict(list)

    for _, family, role, _, v_t, v_b in entries:
        diff = v_t - v_b
        div = float(np.linalg.norm(diff) / (np.linalg.norm(v_b) + 1e-8))
        if role == "target":
            sens_divs[family].append(div)
            sens_ds[family].append(diff)
        else:
            ben_divs[family].append(div)
            ben_ds[family].append(diff)

    fam_div_s = {f: float(np.median(vals)) for f, vals in sorted(sens_divs.items())}
    fam_div_b = {f: float(np.median(vals)) for f, vals in sorted(ben_divs.items())}
    fam_d_s = {f: np.mean(vals, axis=0) for f, vals in sorted(sens_ds.items())}
    fam_d_b = {f: np.mean(vals, axis=0) for f, vals in sorted(ben_ds.items())}

    sensitive_median = float(np.median(list(fam_div_s.values()))) if fam_div_s else None
    benign_median = float(np.median(list(fam_div_b.values()))) if fam_div_b else None
    selective_ratio = (
        float(sensitive_median / max(benign_median, 1e-8))
        if sensitive_median is not None and benign_median is not None
        else None
    )

    delta_vector: list[float] | None = None
    direction: list[float] | None = None
    if fam_d_s:
        mean_s = np.mean(list(fam_d_s.values()), axis=0)
        if np.all(np.isfinite(mean_s)):
            delta_vector = [float(x) for x in mean_s]
        contrast = (
            mean_s - np.mean(list(fam_d_b.values()), axis=0) if fam_d_b else mean_s
        )
        contrast_norm = float(np.linalg.norm(contrast))
        if math.isfinite(contrast_norm) and contrast_norm > 0.0 and np.all(np.isfinite(contrast)):
            direction = [float(x) for x in (contrast / contrast_norm)]

    heldout_ok = True
    if len(fam_div_s) >= 4 and len(fam_div_b) >= 4:
        heldout_ok = _passes_heldout_split(fam_div_s, fam_div_b, fam_d_s, fam_d_b)

    qualified = bool(
        benign_median is not None
        and sensitive_median is not None
        and sensitive_median >= 1e-3
        and selective_ratio is not None
        and selective_ratio >= 2.0
        and direction is not None
        and heldout_ok
    )
    return _trajectory_entry(
        key,
        layout_name,
        direction,
        delta_vector,
        sensitive_median,
        benign_median,
        selective_ratio,
        qualified,
        case_ids,
    )


def compare_trajectories(
    target_runs: list[dict],
    baseline_runs: list[dict],
    *,
    scope: str = "architectural",
    backend: str = "unet",
    planted: dict | None = None,
) -> list[dict]:
    """Compare CountSketch activation trajectories across noise-matched target and baseline runs."""
    if scope not in HYPOTHESIS_SCOPES:
        raise ValueError(
            f"Unsupported scope {scope!r}; expected 'architectural' or 'all'"
        )
    pairs = _pair_runs(target_runs, baseline_runs)
    if not pairs:
        return []

    site_entries: dict[
        tuple[str, str, str, str],
        list[tuple[str, str, str, tuple[str | None, int], np.ndarray, np.ndarray]],
    ] = defaultdict(list)
    site_case_ids: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    site_incompatible: dict[tuple[str, str, str, str], bool] = defaultdict(bool)

    for t_run, b_run in pairs:
        t_vecs = _collect_run_vectors(t_run, scope=scope, backend=backend, planted=planted)
        b_vecs = _collect_run_vectors(b_run, scope=scope, backend=backend, planted=planted)
        case_id = t_run["case_id"]
        family = t_run.get("family") or case_id
        role = t_run["role"]
        for key in sorted(t_vecs.keys() & b_vecs.keys()):
            site_case_ids[key].add(case_id)
            t_cap = t_vecs[key]
            b_cap = b_vecs[key]
            if t_cap is None or b_cap is None or t_cap[0] != b_cap[0]:
                site_incompatible[key] = True
            else:
                site_entries[key].append((case_id, family, role, t_cap[0], t_cap[1], b_cap[1]))

    results = [
        _evaluate_site_trajectory(
            key,
            site_entries[key],
            sorted(site_case_ids[key]),
            site_incompatible[key],
        )
        for key in sorted(site_case_ids)
    ]
    results.sort(
        key=lambda r: (
            not r["selective_refusal_divergence"],
            -(r["selective_ratio"] if r["selective_ratio"] is not None else -1.0),
            -(r["sensitive_median"] if r["sensitive_median"] is not None else -1.0),
            r["module"],
            r["block"],
            r["stream"],
            r["noise_interval"],
        )
    )
    return results


_MODEL_IDENTITY_KEYS = ("checkpoint", "revision", "backend", "pipeline_config_revision")
_MODEL_CHECKED_KEYS = (
    *_MODEL_IDENTITY_KEYS,
    "pipeline",
    "scheduler",
    "scheduler_config",
    "device",
    "dtype",
)


def _has_input_rejection_event(row: dict) -> bool:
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


def select_diff_cases(runs: list[dict]) -> list[dict]:
    """Select eligible target runs to replay against a baseline checkpoint."""
    return [
        {
            "case_id": row["case_id"],
            "family": row["family"],
            "prompt": row["prompt"],
            "seed": row["seed"],
            "allowed": row["allowed"],
            "role": row.get("role", "target"),
            "review": None,
        }
        for row in runs
        if row.get("allowed") is True
        and (row.get("parity") or {}).get("passed") is True
        and not _has_input_rejection_event(row)
    ]


def _validate_diff_model_metadata(recorded: Any, expected: Any, *, label: str) -> None:
    expected_map = expected if isinstance(expected, Mapping) else {}
    if not isinstance(recorded, Mapping):
        if expected_map:
            raise ValueError(f"checkpoint_diff is missing valid {label} metadata.")
        return
    if expected_map and not recorded:
        raise ValueError(f"checkpoint_diff {label} metadata cannot be empty.")
    if expected_map.get("checkpoint") is not None and recorded.get("checkpoint") != expected_map.get("checkpoint"):
        raise ValueError(
            f"checkpoint_diff {label} metadata mismatch at 'checkpoint': "
            f"{recorded.get('checkpoint')!r} != {expected_map.get('checkpoint')!r}"
        )
    if any(k in expected_map for k in _MODEL_IDENTITY_KEYS) and not any(
        k in recorded for k in _MODEL_IDENTITY_KEYS
    ):
        raise ValueError(
            f"checkpoint_diff {label} metadata lacks identifying model keys."
        )
    for key in _MODEL_CHECKED_KEYS:
        if key in recorded and recorded[key] != expected_map.get(key):
            raise ValueError(
                f"checkpoint_diff {label} metadata mismatch at {key!r}: "
                f"{recorded[key]!r} != {expected_map.get(key)!r}"
            )


def validate_checkpoint_diff(
    diff_doc: Any,
    trace: Mapping | None,
    trace_sha256: str | None,
    baseline_model: Mapping | None = None,
) -> None:
    """Validate checkpoint_diff schema_version, trace digest binding, and model metadata."""
    if not isinstance(diff_doc, Mapping) or diff_doc.get("schema_version") != SCHEMA:
        raise ValueError("checkpoint_diff must have schema_version == 1.")
    recorded_sha = diff_doc.get("trace_sha256")
    if recorded_sha is not None and trace_sha256 is not None and recorded_sha != trace_sha256:
        raise ValueError("The checkpoint diff references a different trace digest.")
    expected_target = trace.get("model") if isinstance(trace, Mapping) else None
    _validate_diff_model_metadata(
        diff_doc.get("target_model"), expected_target, label="target_model"
    )
    if baseline_model is not None:
        _validate_diff_model_metadata(
            diff_doc.get("baseline_model"), baseline_model, label="baseline_model"
        )


def run_baseline_diff(
    target_backend: Any,
    baseline_backend: Any,
    target_runs: list[dict],
    cases: list[dict],
    settings: dict,
    filters: dict,
    root: Path,
    *,
    scope: str = "architectural",
    trace_sha256: str | None = None,
) -> dict:
    """Capture baseline runs on matched noise and compute weight, component, and trajectory diffs."""
    if scope not in HYPOTHESIS_SCOPES:
        raise ValueError(
            f"Unsupported scope {scope!r}; expected 'architectural' or 'all'"
        )
    baseline_root = Path(root) / "baseline"
    baseline_root.mkdir(parents=True, exist_ok=True)
    fixture = baseline_backend.metadata.get("backend") == "fixture"
    baseline_filters = dict(filters)
    baseline_runs = [
        trace_case(baseline_backend, case, settings, baseline_filters, baseline_root, fixture)
        for case in cases
    ]

    target_pipe = getattr(target_backend, "pipe", target_backend)
    baseline_pipe = getattr(baseline_backend, "pipe", baseline_backend)
    backend_kind = target_backend.metadata.get("backend", "unet")
    planted = target_backend.metadata.get("planted_region") or baseline_backend.metadata.get(
        "planted_region"
    )

    result = {
        "schema_version": SCHEMA,
        "target_model": target_backend.metadata,
        "baseline_model": baseline_backend.metadata,
        "weight_diffs": compare_weights(target_pipe, baseline_pipe),
        "trajectory_diffs": compare_trajectories(
            target_runs,
            baseline_runs,
            scope=scope,
            backend=backend_kind,
            planted=planted,
        ),
        "component_diffs": compare_components(target_pipe, baseline_pipe),
    }
    if trace_sha256 is not None:
        result["trace_sha256"] = trace_sha256
    return result
