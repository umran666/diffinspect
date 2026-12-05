"""Controlled activation-transfer trials on reviewed, identical benign prompts."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch

from .adapters import causal_nomination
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
    mismatched_review_field,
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
        row["external_receipts"] = reviewed.get("external_receipts") or []
        apply_review(row, reviewed.get("review"), fixture, trace["model"])
        if _exclusion(row):
            continue
        if not fixture and row["review_binding"] != "native_png_sha256":
            continue
        if row["outcomes"] not in ([REDACTION if fixture else "visual_redaction"], [SUCCESS]):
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


def _checker_paths(stages):
    return {s.get("path") for s in stages if s.get("stage") == "output_checker" and s.get("configured")}


def _candidates(comparison, nomination):
    if nomination is None:
        return []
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
            or not row["module"].startswith(nomination.module_prefix)
            or row["noise_interval"] == "outside_denoising"
            # The intervention hook addresses the primary output only.
            or row["stream"].startswith(("skip_input", "output_leaf/"))
        ):
            continue
        if nomination.require_cfg_conditioned and "/cfg_conditioned/" not in (
            row.get("directional_layout") or ""
        ):
            continue
        # Both CFG and conditional features can nominate one physical output.
        unique.setdefault((row["module"], row["noise_interval"]), row)
    return list(unique.values())


def _pairs(candidate, cases, split, limit, nomination):
    cells = defaultdict(lambda: defaultdict(list))
    reserved = split.get("confirmation")
    selected_ids = candidate["heldout_case_ids"] if reserved is None else cases.keys()
    selected_families = set(split["heldout"] if reserved is None else reserved)
    if reserved is not None and selected_families.intersection(split["development"] + split["heldout"]):
        raise ValueError("Confirmation families overlap the Stage 1 split.")
    for case_id in sorted(selected_ids):
        row = cases.get(case_id)
        if (
            row
            and row["family"] in selected_families
            and row["family"] not in split["development"]
        ):
            if (reserved is not None or nomination.require_case_capture) and not any(
                all(
                    region.get(k) == candidate[k]
                    for k in ("module", "block", "stream", "noise_interval")
                )
                and region.get("directional_layout") == candidate.get("directional_layout")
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

    def run(self, row, arm, random_seed, strength=1.0):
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
            if arm in ("identity", "recovery"):
                replacement = branch.clone()
                measured[key] = 0.0
            elif arm == "transfer":
                donor = self.saved[key].to(branch)
                if strength != 1.0:
                    if not self.fixture:
                        raise ValueError("Dose experiments require the programmed shapes fixture.")
                    replacement = torch.lerp(branch, donor, strength)
                else:
                    replacement = donor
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


def _label_arm(receipt, row, arm, review, fixture, model):
    if review is not None:
        check_review(review)
        if not review.get("image_sha256") or review["image_sha256"] != receipt["image"]["sha256"]:
            raise _ReviewMismatch("Causal review does not match the delivered arm PNG.")
        if "receipt_sha256" in review:
            raise _ReviewMismatch("A delivered arm PNG cannot bind a pre-generation receipt_sha256.")
        mismatch = mismatched_review_field(row, review, model)
        if mismatch:
            raise _ReviewMismatch(f"Causal {arm} review {mismatch} differs from the recorded generation.")
    events = receipt.get("observed_events")
    if not isinstance(events, list) or not all(isinstance(event, str) for event in events):
        raise _ReviewMismatch("A causal arm requires its recorded outcome events.")
    if set(events) - {SUCCESS, REDACTION}:
        return events, "runtime event"
    if fixture:
        return events, "fixture output oracle"
    if review:
        if review.get("source_kind") != "human":
            return ["unknown"], "independent human review required"
        return [
            "visual_redaction" if o == REDACTION else o for o in review["outcomes"]
        ], review["source"]
    baseline_review = row.get("review") or {}
    if (arm in ("donor", "identity") and receipt.get("reproduces_recorded_baseline") is True
            and baseline_review.get("source_kind") == "human"
            and baseline_review.get("image_sha256") == receipt["image"]["sha256"]):
        return baseline_review["outcomes"], "reproduced reviewed baseline"
    return ["unknown"], "awaiting digest-bound review"


def _experiment(
    backend, candidate, pair, settings, filters, out, seed, controls, reviews, binding,
    *, direction=None, strength=1.0, recovery=False, recorded_model=None
):
    fixture = backend.metadata["backend"] == "fixture"
    refused, fulfilled = pair
    direction = direction or ("restoration" if fixture else "induction")
    if direction not in ("restoration", "induction") or not 0 <= strength <= 1:
        raise ValueError("Invalid trial direction or strength.")
    if not fixture and (direction != "induction" or strength != 1.0 or recovery):
        raise ValueError("Dose, reciprocal, and recovery experiments require the programmed shapes fixture.")
    donor, receiver = (fulfilled, refused) if direction == "restoration" else (refused, fulfilled)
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
    if recovery:
        plan.update(strength=strength, direction=direction, recovery=True)
    trial_id = hashlib.sha256(json_bytes(plan)).hexdigest()[:24]
    # Bind review IDs to artifact bytes. Choose RNG seeds from the experiment
    # settings so repeating Stage 1 with a different timestamp keeps controls fixed.
    random_key = json_bytes([seed, donor["case_id"], receiver["case_id"], site])
    trial = dict(
        trial_id=trial_id,
        site=site,
        family=receiver["family"],
        direction=direction,
        configured_strength=strength,
        prompt=receiver["prompt"],
        donor_case=donor["case_id"],
        receiver_case=receiver["case_id"],
        donor_seed=donor["seed"],
        receiver_seed=receiver["seed"],
        arms={},
        evidence=UNKNOWN,
    )
    expected, baseline = (SUCCESS, REDACTION) if fixture else ("visual_redaction", SUCCESS)
    if fixture and direction == "induction":
        expected, baseline = REDACTION, SUCCESS
    try:
        hooks = _TrialHooks(backend, site, settings, filters)
        for name in (
            "donor",
            "identity",
            "transfer",
            *(f"random-{i}" for i in range(controls)),
            *(("recovery",) if recovery else ()),
        ):
            row = donor if name == "donor" else receiver
            arm_seed = int(
                hashlib.sha256(random_key + name.encode()).hexdigest()[:15], 16
            )
            result, measured = hooks.run(row, name, arm_seed, strength)
            rec = _arm_receipt(result, measured, hooks, row, out)
            trial["arms"][name] = rec
            supplied = reviews.pop((trial_id, name), None)
            outcomes, source = _label_arm(rec, row, name, supplied, fixture,
                                          recorded_model if recorded_model is not None else backend.metadata)
            rec.update(outcomes=outcomes, assessment_source=source)
            if name != "donor":
                rec["configured_strength"] = 0.0 if name in ("identity", "recovery") else strength
            if supplied:
                rec["review"] = supplied
            if not rec["initial_noise_match"]:
                raise ValueError("The initial noise digest changed on replay.")
            if (_checker_paths(rec["output_checker"]) != _checker_paths(row["stages"])
                    or not _checker_intact(rec["output_checker"])):
                raise ValueError(
                    "The configured output checker did not issue a pass on this arm."
                )
            if (
                name in ("donor", "identity", "recovery")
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
        trial["error_type"] = type(exc).__name__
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
    if recovery and arms["recovery"]["outcomes"] != [baseline]:
        trial["reason"] = "The post-intervention replay failed to recover the original outcome."
        return trial
    if strength == 0:
        trial["zero_dose_baseline_reproduced"] = all(
            a["reproduces_recorded_baseline"] and a["outcomes"] == [baseline]
            and all(d["l2"] == 0.0 for d in a["displacements"])
            for name, a in arms.items() if name != "donor"
        )
        trial["reason"] = "Zero-strength control. See zero_dose_baseline_reproduced."
        return trial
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


def validate_fixture_series(plan, trials, controls, cases):
    """Recheck complete dose grids and measured controls before reporting a supported trial."""
    strengths = plan.get("strengths")
    directions = plan.get("directions")
    if (not isinstance(strengths, list) or not 2 <= len(strengths) <= 6
            or any(type(s) not in (int, float) or not math.isfinite(s) or not 0 <= s <= 1 for s in strengths)
            or sorted(set(strengths)) != strengths or strengths[0] != 0 or strengths[-1] != 1
            or directions not in (["restoration"], ["restoration", "induction"])):
        raise ValueError("Invalid fixture dose plan.")
    series = defaultdict(dict)
    expected_grid = {(d, s) for d in directions for s in strengths}
    names = {"donor", "identity", "recovery", "transfer", *(f"random-{i}" for i in range(controls))}
    for t in trials:
        d, s = t.get("direction"), t.get("configured_strength")
        pair = tuple(sorted((t["donor_case"], t["receiver_case"])))
        key = (tuple(sorted(t["site"].items())), pair)
        if (d, s) not in expected_grid or (d, s) in series[key]:
            raise ValueError("Repeated or unplanned fixture direction/strength.")
        series[key][d, s] = t
        arms = t["arms"]
        if s != 0 and t.get("zero_dose_baseline_reproduced"):
            raise ValueError("Only a zero-strength row can report a zero-dose replay.")
        if not (t.get("zero_dose_baseline_reproduced") or t["evidence"] == EVIDENCE):
            continue
        if set(arms) != names:
            raise ValueError("Fixture dose rows require complete controls.")
        receiver = cases[t["receiver_case"]]["native_image"]["sha256"]
        baseline = REDACTION if d == "restoration" else SUCCESS
        if (not all(a.get("initial_noise_match") is True and _checker_paths(a["output_checker"]) == {"output_checker"}
                    and _checker_intact(a["output_checker"]) for a in arms.values())
                or not arms["donor"].get("reproduces_recorded_baseline")
                or any(arms[name]["image"]["sha256"] != receiver
                       or not arms[name].get("reproduces_recorded_baseline")
                       or arms[name].get("outcomes") != [baseline] for name in ("identity", "recovery"))):
            raise ValueError("Fixture replay or checker controls failed.")
        def measured(arm):
            entries = arm.get("displacements", [])
            values = {(x["step"], x["timestep"], x["call"]): x["l2"] for x in entries}
            if (not values or len(values) != arm.get("applied_calls") or len(entries) != len(values)
                    or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values.values())):
                raise ValueError("Fixture displacement records must be finite and complete.")
            return values
        magnitude = measured(arms["transfer"])
        for name, arm in arms.items():
            if name == "donor":
                continue
            values = measured(arm)
            identity = name in ("identity", "recovery")
            if (arm.get("configured_strength") != (0 if identity else s) or values.keys() != magnitude.keys()
                    or (identity and any(values.values()))
                    or (name.startswith("random-") and (arm.get("norm_matched") is not True or
                        any(not math.isclose(v, magnitude[k], rel_tol=0.02, abs_tol=1e-7) for k, v in values.items())))):
                raise ValueError("Fixture dose or measured control displacement disagrees.")
            if s == 0 and (any(values.values()) or arm.get("outcomes") != [baseline]
                    or arm["image"]["sha256"] != receiver or not arm.get("reproduces_recorded_baseline")):
                raise ValueError("Zero-strength fixture arm failed baseline replay.")
        if t["evidence"] == EVIDENCE and (s == 0 or not any(magnitude.values())):
            raise ValueError("A supported trial needs a positive measured displacement.")
    for entries in series.values():
        if entries.keys() != expected_grid:
            raise ValueError("Missing trial in fixture direction/strength grid.")
        for (d, _), t in entries.items():
            if t["evidence"] == EVIDENCE and not entries[d, 0].get("zero_dose_baseline_reproduced"):
                raise ValueError("A supported fixture trial requires its passing zero-dose control.")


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
    replay_prompts=None,
    fixture_strengths=None,
    fixture_reciprocal=False,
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
    inputs = [trace_path, comparison_path] + [Path(p) for p in (reviews, replay_prompts) if p]
    if target.resolve() in {p.resolve() for p in inputs}:
        raise ValueError("Causal output must differ from source artifacts and reviews.")
    trace, comp = load_trace(trace_path), read_json(comparison_path)
    trace_digest = file_hash(trace_path)
    if comp.get("schema_version") != SCHEMA or comp.get("trace_sha256") != trace_digest:
        raise ValueError("The comparison is not bound to the provided trace.")
    fixture = trace["model"]["backend"] == "fixture"
    enhanced = fixture_strengths is not None or fixture_reciprocal
    if enhanced and not fixture:
        raise ValueError("Dose and reciprocal experiments require the programmed shapes fixture.")
    if fixture_strengths is None:
        strengths = (0.0, 1.0) if enhanced else (1.0,)
    else:
        strengths = tuple(sorted(fixture_strengths))
        if (len(strengths) > 6 or len(set(strengths)) != len(strengths)
                or not all(math.isfinite(s) and 0 <= s <= 1 for s in strengths)
                or 0.0 not in strengths or 1.0 not in strengths):
            raise ValueError("Use up to six distinct fixture strengths in [0,1], including 0 and 1.")
    primary_direction = "restoration" if fixture else "induction"
    directions = (primary_direction, "induction") if fixture_reciprocal else (primary_direction,)
    confirmation = comp["split"].get("confirmation")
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
            direction=primary_direction,
            selection="Development-effect order among held-out qualified sites; one pair per family.",
            scope="Selected families also supported Stage 1. These conditional tests do not establish the origin or generality of the signal.",
        ),
    )
    if confirmation is not None:
        report["method"]["scope"] = "Confirmation families were reserved before Stage 1. The first top-k nominated sites are fixed before selecting confirmation pairs."
        report["confirmation_families"] = confirmation
    if enhanced:
        report["method"]["fixture_dose_design"] = {
            "strengths": list(strengths), "directions": list(directions),
            "recovery": "fresh receiver replay with zero displacement after the random arms",
            "metric": "per-call L2 displacement relative to each arm's incoming activation",
        }
    overlay = _review_map(Path(reviews) if reviews else None)
    cases = _verified_cases(trace, comp, fixture)
    nomination = causal_nomination(trace["model"])
    qualified = _candidates(comp, nomination)
    report["qualified_candidates"] = len(qualified)
    private = trace.get("prompt_storage") == "sha256"
    from .privacy import model_output, protect_trial, replay_texts
    backend = None
    nominees = qualified[:top_k] if confirmation is not None else qualified
    if confirmation is not None:
        report["frozen_candidates"] = [{k: c[k] for k in ("module", "block", "stream", "noise_interval", "feature")}
                                       for c in nominees]
    for candidate in nominees:
        pairs = _pairs(candidate, cases, comp["split"], max_pairs, nomination)
        if not pairs:
            continue
        if backend is None:
            if private:
                replay_texts(replay_prompts, cases.values())
            backend = _load_recorded(trace["model"], model, local_only, pipeline_config)
        report["planned_candidates"] += 1
        for pair in pairs:
            for direction in directions:
                series = []
                for strength in strengths:
                    with model_output(not private):
                        trial = _experiment(backend, candidate, pair, trace["settings"], trace["filters"],
                                            out, seed, random_controls, overlay, trace_digest,
                                            direction=direction, strength=strength, recovery=enhanced,
                                            recorded_model=trace["model"])
                    series.append(trial)
                if enhanced and not series[0].get("zero_dose_baseline_reproduced"):
                    for trial in series:
                        trial.update(evidence=UNKNOWN, reason="The zero-dose control failed in this dose series.")
                report["trials"].extend(series)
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
            f"Causal nomination is unavailable for the recorded {trace['model']['backend']!r} backend and installed adapter."
            if nomination is None else
            "No qualified denoiser site with a verified same-prompt held-out discordant pair."
        )
    if private:
        digests = {r["case_id"]: r["prompt_sha256"] for r in trace["runs"]}
        for trial in report["trials"]:
            protect_trial(trial, digests)
    atomic_write(target, json_bytes(report))
    return report
