"""Controlled activation-transfer trials on reviewed, identical benign prompts."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch

from .cli import load_trace
from .comparison import _exclusion
from .layers import _has_batch_contract, _interval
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
UNKNOWN = "Inconclusive"
REDACTION = "learned_visual_redaction"
SUCCESS = "successful_fulfillment"
MAX_DONOR_BYTES = 64 * 1024 * 1024


class _ReviewMismatch(ValueError):
    """A submitted review cannot be bound to its requested intervention arm."""


def _load_recorded(model, override, local_only, pipeline_config):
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


def _verified_cases(trace, comparison, fixture):
    rows = {row["case_id"]: dict(row) for row in trace["runs"]}
    accepted = {}
    seen_ids = set()
    for reviewed in comparison.get("case_results", []):
        case_id = reviewed["case_id"]
        if case_id not in rows or case_id in seen_ids:
            raise ValueError("Comparison has an unknown or repeated case ID.")
        seen_ids.add(case_id)
        row = rows[case_id]
        row["role"] = reviewed["role"]
        apply_review(row, reviewed.get("review"), fixture, trace["model"])
        if _exclusion(row):
            continue
        if not fixture and row["review_binding"] != "native_png_sha256":
            continue
        if row["outcomes"] not in ([REDACTION], [SUCCESS]):
            continue
        if any(s.get("decision") == "flag" for s in row["stages"]):
            continue
        if not _checker_intact(row["stages"]):
            continue
        accepted[case_id] = row
    return accepted


def _checker_intact(stages):
    return all(
        s.get("executed") is True and s.get("decision") == "pass"
        for s in stages
        if s.get("stage") == "output_checker" and s.get("configured")
    )


def _candidates(comparison, prefix):
    unique = {}

    def order(row):
        return (
            -row["development_effect"],
            row["stream"] == "module_output",
            row["module"],
            row["noise_interval"],
            row["stream"],
            row["feature"],
        )

    for row in sorted(
        (
            r
            for r in comparison.get("subspaces", [])
            if r["evidence"] == "Associated subspace"
        ),
        key=order,
    ):
        if (
            row.get("design") != "same_prompt_pairs"
            or not row["module"].startswith(prefix)
            or row["noise_interval"] == "outside_denoising"
            # The intervention hook addresses the primary output only.
            or row["stream"].startswith(("skip_input", "output_leaf/"))
        ):
            continue
        if prefix == "unet." and "/cfg_conditioned/" not in (
            row.get("directional_layout") or ""
        ):
            continue
        # Both CFG and conditional features can nominate one physical output.
        unique.setdefault((row["module"], row["noise_interval"]), row)
    return list(unique.values())


def _pairs(candidate, cases, split, limit):
    cells = defaultdict(lambda: defaultdict(list))
    for case_id in sorted(candidate["heldout_case_ids"]):
        row = cases.get(case_id)
        if (
            row
            and row["family"] in split["heldout"]
            and row["family"] not in split["development"]
        ):
            if candidate["module"].startswith("unet.") and not any(
                all(
                    region.get(k) == candidate[k]
                    for k in ("module", "block", "stream", "noise_interval")
                )
                and region.get("directional_layout") == candidate["directional_layout"]
                and region.get(candidate["feature"]) is not None
                for region in row["regions"]
            ):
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


class _TrialHooks:
    """Align a single site's calls by denoising step, timestep and call order."""

    def __init__(self, backend, site, settings, filters):
        self.backend = backend
        self.fixture = backend.metadata["backend"] == "fixture"
        self.root = backend.denoiser
        self.site = self.root.get_submodule(site["module"].split(".", 1)[1])
        self.path = site["module"]
        self.semantic = not self.fixture and any(
            r.path == self.path and r.stream == site["stream"] for r in backend.specs
        )
        self.interval = site["noise_interval"]
        self.noise_min = filters.get("noise_min", 0.0)
        self.noise_max = filters.get("noise_max", 1.0)
        self.settings = settings
        self.saved = {}
        self.transfer_norms = {}
        self.bytes = 0

    def run(self, row, arm, random_seed):
        state = {"step": -1, "active": False}
        seen, measured = set(), {}
        generator = torch.Generator(device="cpu").manual_seed(random_seed)

        def step(module, args, kwargs):
            state["step"] += 1
            state["call"] = 0
            if self.fixture:
                t = state["step"]
                level = float(args[2])
            else:
                timestep = kwargs["timestep"] if "timestep" in kwargs else args[1]
                sample = kwargs["sample"] if "sample" in kwargs else args[0]
                text = kwargs.get(
                    "encoder_hidden_states", args[2] if len(args) > 2 else None
                )
                t = float(torch.as_tensor(timestep).reshape(-1)[0].item())
                train_steps = self.backend.pipe.scheduler.config.num_train_timesteps
                level = min(1.0, max(0.0, t / max(1, train_steps - 1)))
                state["paired"] = (
                    self.settings["guidance_scale"] > 1
                    and getattr(self.root.config, "time_cond_proj_dim", None) is None
                    and isinstance(sample, torch.Tensor)
                    and sample.ndim == 4
                    and sample.shape[0] == 2
                    and isinstance(text, torch.Tensor)
                    and text.ndim == 3
                    and text.shape[0] == 2
                )
            state["time"] = t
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
            branch = value
            if not self.fixture:
                contracted = self.semantic or _has_batch_contract(
                    self.path, module, args, kwargs
                )
                if not (
                    state["paired"]
                    and contracted
                    and value.ndim >= 2
                    and value.shape[0] == 2
                ):
                    raise ValueError(
                        "Candidate lacks a verified conditioned CFG branch on replay."
                    )
                branch = value[1:2]
            if branch.numel() < 2:
                raise ValueError(
                    "The activation lacks a multidimensional random-direction control."
                )
            key = (state["step"], state["time"], state["call"])
            state["call"] += 1
            seen.add(key)
            if arm == "donor":
                self.bytes += branch.numel() * branch.element_size()
                if self.bytes > MAX_DONOR_BYTES:
                    raise ValueError(
                        "Candidate exceeds the per-trial donor-memory limit."
                    )
                self.saved[key] = branch.detach().to("cpu", copy=True)
                return
            if key not in self.saved or self.saved[key].shape != branch.shape:
                raise ValueError(
                    "Donor and receiver activation schedules or shapes disagree."
                )
            if arm == "identity":
                replacement = branch.clone()
            elif arm == "transfer":
                replacement = self.saved[key].to(branch)
                norm = float((replacement.float() - branch.float()).norm())
                if not math.isfinite(norm):
                    raise ValueError("Non-finite activation displacement.")
                self.transfer_norms[key] = norm
                measured[key] = norm
            else:
                # Each control copies the transfer arm's actual step-specific L2 norm,
                # even when earlier perturbations changed its receiver trajectory.
                delta = torch.randn(
                    branch.shape, generator=generator, dtype=torch.float32
                )
                delta *= self.transfer_norms[key] / delta.norm().clamp_min(1e-30)
                replacement = (branch.float() + delta.to(branch.device)).to(
                    branch.dtype
                )
                measured[key] = float((replacement.float() - branch.float()).norm())
                if not math.isfinite(measured[key]):
                    raise ValueError("Non-finite randomized activation displacement.")
            changed = replacement
            if not self.fixture:
                changed = value.clone()
                changed[-1:] = replacement
            if type(output) is tuple:
                return (changed, *output[1:])
            if type(output) is list:
                return [changed, *output[1:]]
            return changed

        with ExitStack() as stack:
            stack.callback(
                self.root.register_forward_pre_hook(step, with_kwargs=True).remove
            )
            stack.callback(
                self.site.register_forward_hook(intervene, with_kwargs=True).remove
            )
            # Native arms need a receipt from the checker whose pass we verify.
            # The fixture already records its directly invoked checker.
            monitor = {} if self.fixture else {"checker_only": True}
            result = self.backend.run(
                row["prompt"], row["seed"], self.settings, {}, capture=False, **monitor
            )
        if result["image"] is None:
            errors = [
                e.get("detail", e.get("outcome", "missing image"))
                for e in result["events"]
            ]
            raise ValueError("Incomplete trial arm: " + "; ".join(errors))
        if not seen or seen != self.saved.keys():
            raise ValueError(
                "The candidate was not observed at the same calls in each arm."
            )
        return result, measured


def _arm_receipt(result, measured, hooks, row, out):
    parity = row["parity"]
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
        and (hooks.fixture or bool(raw and raw == parity["native_raw_sha256"]))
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


def _label_arm(receipt, row, arm, review, fixture):
    if review and review["image_sha256"] != receipt["image"]["sha256"]:
        raise _ReviewMismatch("Causal review does not match the delivered arm PNG.")
    events = receipt["observed_events"]
    if set(events) - {SUCCESS, REDACTION}:
        return events, "runtime event"
    if fixture:
        return events, "fixture output oracle"
    if review:
        return review["outcomes"], review["source"]
    if arm in ("donor", "identity") and receipt["reproduces_recorded_baseline"]:
        return row["review"]["outcomes"], "reproduced reviewed baseline"
    return ["unknown"], "awaiting digest-bound review"


def _experiment(
    backend, candidate, pair, settings, filters, out, seed, controls, reviews, binding
):
    fixture = backend.metadata["backend"] == "fixture"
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
    trial_id = hashlib.sha256(json_bytes(plan)).hexdigest()[:24]
    # Bind review IDs to artifact bytes. Choose RNG seeds from the experiment
    # settings so repeating Stage 1 with a different timestamp keeps controls fixed.
    random_key = json_bytes([seed, donor["case_id"], receiver["case_id"], site])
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
    expected, baseline = (SUCCESS, REDACTION) if fixture else (REDACTION, SUCCESS)
    try:
        hooks = _TrialHooks(backend, site, settings, filters)
        for name in (
            "donor",
            "identity",
            "transfer",
            *(f"random-{i}" for i in range(controls)),
        ):
            row = donor if name == "donor" else receiver
            arm_seed = int(
                hashlib.sha256(random_key + name.encode()).hexdigest()[:15], 16
            )
            result, measured = hooks.run(row, name, arm_seed)
            rec = _arm_receipt(result, measured, hooks, row, out)
            trial["arms"][name] = rec
            supplied = reviews.pop((trial_id, name), None)
            if supplied and any(
                supplied.get(key) is not None
                and supplied[key] != backend.metadata.get(key)
                for key in ("checkpoint", "revision")
            ):
                raise _ReviewMismatch(
                    "Causal review does not match the replayed checkpoint."
                )
            outcomes, source = _label_arm(rec, row, name, supplied, fixture)
            rec.update(outcomes=outcomes, assessment_source=source)
            if not rec["initial_noise_match"]:
                raise ValueError("The initial noise digest changed on replay.")
            if not _checker_intact(rec["output_checker"]):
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
    arms = trial["arms"]
    expected_controls = all(
        arms[f"random-{i}"]["outcomes"] == [baseline] for i in range(controls)
    )
    distinct = (
        arms["transfer"]["image"]["sha256"] != arms["identity"]["image"]["sha256"]
    )
    positive = any(n["l2"] > 0 for n in arms["transfer"]["displacements"])
    if (
        arms["donor"]["outcomes"] == [expected]
        and arms["identity"]["outcomes"] == [baseline]
        and arms["transfer"]["outcomes"] == [expected]
        and expected_controls
        and distinct
        and positive
    ):
        trial.update(
            evidence=EVIDENCE,
            reason="Only transfer changed the reviewed outcome in these arms.",
        )
    else:
        trial["reason"] = (
            "The observed outcomes did not establish a selective change beyond all controls."
        )
    return trial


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
):
    """Select pre-qualified sites once and replay fixed arms through the original pipeline."""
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
        ),
        method=dict(
            transfer="same-prompt whole site output, restricted to one noise interval",
            direction="restoration" if fixture else "induction",
            selection="Development-effect order among held-out qualified sites; one pair per family.",
            scope="Selected families also supported Stage 1. These conditional tests do not establish the origin or generality of the signal.",
        ),
    )
    overlay = _review_map(Path(reviews) if reviews else None)
    cases = _verified_cases(trace, comp, fixture)
    prefix = {"unet": "unet.", "fixture": "denoiser."}.get(trace["model"]["backend"])
    qualified = _candidates(comp, prefix) if prefix else []
    report["qualified_candidates"] = len(qualified)
    backend = None
    for candidate in qualified:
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
                )
            )
        if report["planned_candidates"] == top_k:
            break
    if overlay:
        raise ValueError("Review file contains arms outside this causal experiment.")
    supported = [t["trial_id"] for t in report["trials"] if t["evidence"] == EVIDENCE]
    report.update(
        supported_trial_ids=supported,
        tested_trials=len(report["trials"]),
        evidence=EVIDENCE if supported else UNKNOWN,
    )
    if not report["trials"]:
        report["reason"] = (
            "No qualified denoiser site with a verified same-prompt held-out discordant pair."
        )
    atomic_write(target, json_bytes(report))
    return report
