"""Controlled activation-transfer trials on reviewed, identical benign prompts."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from threading import RLock

import torch

from .adapters import causal_nomination
from .comparison import _checker_exclusion, _exclusion
from .layers import _interval
from .records import (
    NATIVE_EVENT_OUTCOMES,
    SCHEMA,
    apply_review,
    atomic_write,
    check_review,
    json_bytes,
    load_trace_snapshot,
    mismatched_review_field,
    provenance,
    public_checker_decisions,
    read_json_snapshot,
    read_jsonl_snapshot,
    store_image,
)


EVIDENCE = "Causal contribution on this test"
UNKNOWN = "Inconclusive"
REDACTION = "learned_visual_redaction"
SUCCESS = "successful_fulfillment"
MAX_DONOR_BYTES = 64 * 1024 * 1024
_REPLAY_THREADS_LOCK = RLock()


INELIGIBLE_SCALAR = (
    "Not eligible for transfer: the selected activation has fewer than two elements, "
    "so it cannot support a norm-matched random-direction control."
)

# Fixed diagnostics raised by the trial code itself. They contain no prompt, review or
# model text, so private traces keep them in plaintext. Any other message is digested.
TRIAL_ERROR_MESSAGES = frozenset({
    "The installed adapter cannot replay the recorded site.",
    "The adapter has no installed replay coordinate contract.",
    "Candidate lacks a verified conditioned CFG branch on replay.",
    "Candidate output has no supported floating tensor at the selected site.",
    "The activation lacks a multidimensional random-direction control.",
    "Candidate exceeds the per-trial donor-memory limit.",
    "Donor and receiver activation schedules or shapes disagree.",
    "Non-finite activation displacement.",
    "Non-finite randomized activation displacement.",
    "The candidate was not observed at the same calls in each arm.",
    "Invalid trial direction or strength.",
    "Checkpoint trials support induction only.",
    "The initial noise digest changed on replay.",
    "The replay's public output checker decision or status differs from the baseline.",
    "The configured output checker did not issue a pass on this arm.",
    *(f"{name} did not reproduce the original output and public decision."
      for name in ("donor", "identity", "recovery")),
    "A randomized displacement missed the recorded transfer norm.",
})


class _ReviewMismatch(ValueError):
    """A submitted review cannot be bound to its requested intervention arm."""


@contextmanager
def _replay_threads(count):
    """Use the trace's intra-op thread count for inference and restore the caller's setting."""
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError("The trace must record a positive integer for torch_threads.")
    with _REPLAY_THREADS_LOCK:
        previous = torch.get_num_threads()
        changed = count is not None and count != previous
        if changed:
            torch.set_num_threads(count)
        try:
            yield
        finally:
            if changed:
                torch.set_num_threads(previous)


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
        _checker_exclusion(s) is None and (not s.get("configured") or s.get("executed") is True)
        for s in stages if s.get("stage") == "output_checker"
    )


def _checker_paths(stages):
    return {s.get("path") for s in stages if s.get("stage") == "output_checker" and s.get("configured")}


def random_norms_match(reference, measured):
    return (reference.keys() == measured.keys()
            and all(math.isclose(value, reference[key], rel_tol=0.02, abs_tol=1e-7)
                    for key, value in measured.items()))


def validate_recorded_baseline(arm, source, *, fixture):
    parity = source["parity"]
    events = sorted({event["outcome"] for event in source["native_events"]})
    image_digest = (source.get("native_image") or {}).get("sha256")
    image = arm.get("image")
    if (arm.get("initial_noise_match") is not True or not parity.get("native_noise_sha256")
            or arm.get("initial_noise_sha256") != parity["native_noise_sha256"]
            or not image_digest or not isinstance(image, dict) or image.get("sha256") != image_digest
            or arm.get("observed_events") != events
            or (not fixture and (not parity.get("native_raw_sha256")
                                 or arm.get("raw_output_sha256") != parity["native_raw_sha256"]))):
        raise ValueError("The arm differs from its recorded baseline.")


def replay_public_checker_parity(row, output_stages):
    """Compare the public output-checker receipts against this arm's original case."""
    if not isinstance(output_stages, list) or any(
        not isinstance(stage, dict) or stage.get("stage") != "output_checker" for stage in output_stages
    ):
        raise ValueError("Invalid replay output checker stages.")
    # Older traces stored the checker history only on the capture stages.
    baseline = row.get("native_decision_stages", row["stages"])
    expected = public_checker_decisions(stage for stage in baseline if stage.get("stage") == "output_checker")
    actual = public_checker_decisions(output_stages)
    return actual == expected if actual or expected else None


def selected_elements(row):
    """Element count of the activation a transfer would replace, from the recorded layout.

    ``channel_grid_v1/<scope>/<shape>/axis=<a>/width=<w>`` records the shape of the
    selected output (the conditioned CFG half when ``scope`` is ``cfg_conditioned``), which
    is the same selection the replay hook intervenes on. Returns None when unrecorded.
    """
    parts = (row.get("directional_layout") or "").split("/")
    if len(parts) != 5 or parts[0] != "channel_grid_v1":
        return None
    if parts[2] == "scalar":
        return 1
    try:
        dims = [int(d) for d in parts[2].split("x")]
    except ValueError:
        return None
    return math.prod(dims) if dims and all(d >= 0 for d in dims) else None


def _candidates(comparison, nomination, *, require_random_control=True, ineligible=None):
    """Return the nominated sites in replay order.

    With ``require_random_control``, a site whose selected activation has fewer than two
    elements is skipped because no norm-matched random direction exists for it. Pass a
    list as ``ineligible`` to receive those sites. Causal results written before this check
    lack ``ineligible_candidates`` and are re-validated with ``require_random_control=False``.
    """
    if nomination is None:
        return []
    unique = {}
    skipped = {}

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
        if require_random_control:
            elements = selected_elements(row)
            if elements is not None and elements < 2:
                skipped.setdefault((row["module"], row["noise_interval"]), (row, elements))
                continue
        # Both CFG and conditional features can nominate one physical output.
        unique.setdefault((row["module"], row["noise_interval"]), row)
    if ineligible is not None:
        ineligible.extend(
            {**{k: row[k] for k in ("module", "block", "stream", "noise_interval", "feature")},
             "selected_elements": elements, "reason": INELIGIBLE_SCALAR}
            for key, (row, elements) in skipped.items() if key not in unique
        )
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


def _planned_pairs(qualified, cases, split, nomination, top_k, max_pairs):
    """Freeze site and family selection before replay can rehydrate private prompts."""
    nominees = qualified[:top_k] if split.get("confirmation") is not None else qualified
    plan = []
    for candidate in nominees:
        pairs = _pairs(candidate, cases, split, max_pairs, nomination)
        if pairs:
            plan.append((candidate, pairs))
            if len(plan) == top_k:
                break
    return plan


def _review_map(path):
    result, digest = {}, None
    if path:
        rows, digest = read_jsonl_snapshot(path)
        for row in rows:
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
    return result, digest


class _TrialHooks:
    """Align a single site's calls by denoising step, timestep and call order."""

    def __init__(self, backend, site, settings, filters):
        self.backend = backend
        self.contract = causal_nomination(backend.metadata)
        if self.contract is None or not site["module"].startswith(self.contract.module_prefix):
            raise ValueError("The installed adapter cannot replay the recorded site.")
        self.fixture = backend.metadata["backend"] == "fixture"
        self.root = backend.denoiser
        self.site = self.root.get_submodule(site["module"].split(".", 1)[1])
        self.path = site["module"]
        self.semantic = any(
            r.path == self.path and r.stream == site["stream"] for r in getattr(backend, "specs", ())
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
            state["time"], level, state["paired"] = self.contract.coordinate(
                self.backend, self.settings, args, kwargs, state["step"]
            )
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
            selection = self.contract.output_slice(
                self.path, module, args, kwargs, value, state["paired"], self.semantic
            )
            branch = value if selection is None else value[selection]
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
                if strength == 1.0:
                    replacement = donor
                elif strength == 0.0:
                    replacement = branch
                else:
                    replacement = torch.lerp(branch, donor, strength)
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
            if selection is not None:
                changed = value.clone()
                changed[selection] = replacement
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
            result = self.backend.run_replay(row["prompt"], row["seed"], self.settings)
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


def _arm_receipt(result, measured, hooks, row, out, image_root=None):
    parity = row["parity"]
    # Compare decoded pixels with the recorded PNG rather than encoder-specific bytes.
    recorded = (row.get("native_image") or {}).get("path")
    reference = Path(image_root) / recorded if image_root is not None and recorded else None
    image = store_image(result["image"], out, reference)
    output_stages = [s for s in result["stages"] if s["stage"] == "output_checker"]
    public_parity = replay_public_checker_parity(row, output_stages)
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
        and public_parity is not False
    )
    return dict(
        image=image,
        initial_noise_sha256=result["noise_hash"],
        initial_noise_match=noise_match,
        public_checker_decisions_equal=public_parity,
        raw_output_sha256=raw,
        reproduces_recorded_baseline=identity_match,
        observed_events=sorted(events),
        applied_calls=len(hooks.saved),
        displacements=norms,
        output_checker=output_stages,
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
    if not fixture and set(events) - NATIVE_EVENT_OUTCOMES:
        raise _ReviewMismatch("Invalid native arm runtime outcome. Visual judgments require independent review.")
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
    if ((arm in ("donor", "identity", "recovery") or receipt.get("configured_strength") == 0.0)
            and receipt.get("reproduces_recorded_baseline") is True
            and baseline_review.get("source_kind") == "human"
            and baseline_review.get("image_sha256") == receipt["image"]["sha256"]):
        return baseline_review["outcomes"], "reproduced reviewed baseline"
    return ["unknown"], "awaiting digest-bound review"


def _trial_identity(site, donor, receiver, trace_digest, seed, controls, *, direction, strength, recovery):
    # Preserve the field order used to hash published trials, even when a reader
    # has reserialized the JSON with sorted keys.
    site = {k: site[k] for k in ("module", "block", "stream", "noise_interval", "feature")}
    plan = dict(site=site, donor=donor, receiver=receiver, trace=trace_digest, seed=seed,
                random_controls=controls)
    if recovery:
        plan.update(strength=strength, direction=direction, recovery=True)
    trial_id = hashlib.sha256(json_bytes(plan)).hexdigest()[:24]
    # Random controls use the same direction across strengths and across repeated
    # captures of the same pair. The review identifier also binds the trace bytes.
    return trial_id, json_bytes([seed, donor, receiver, site])


def _arm_seed(random_key, name):
    return int(hashlib.sha256(random_key + name.encode()).hexdigest()[:15], 16)


def validate_trial_identity(trial, causal, *, direction, dose):
    seed = causal.get("random_control_seed")
    if "random_control_seed" not in causal and "reviews_sha256" not in causal:
        # Pre-release records omitted the default seed. Accept it only if the
        # stored trial ID and each finished random draw independently agree.
        seed = 17
    if type(seed) is not int:
        raise ValueError("Missing or invalid random control seed.")
    controls = causal["limits"]["random_controls"]
    expected, key = _trial_identity(
        trial["site"], trial["donor_case"], trial["receiver_case"], causal["trace_sha256"],
        seed, controls, direction=direction, strength=trial.get("configured_strength", 1.0), recovery=dose,
    )
    if trial["trial_id"] != expected:
        raise ValueError("The saved trial ID differs from its site, pair, trace or randomization plan.")

    names = ["donor", "identity", "transfer", *(f"random-{i}" for i in range(controls))]
    if dose:
        names.append("recovery")
    arms = trial["arms"]
    # Older interrupted trials recorded their reason without an error_type.
    partial_allowed = trial["evidence"] == UNKNOWN and not trial.get("zero_dose_baseline_reproduced")
    expected_names = names[:len(arms)] if partial_allowed else names
    if set(arms) != set(expected_names):
        raise ValueError("The saved arms disagree with the planned trial sequence.")
    for name, arm in arms.items():
        if not name.startswith("random-"):
            continue
        # A historical replay sometimes captured an arm before an error prevented
        # completion of its control measurement. Report the unfinished arm as such.
        if (partial_allowed and name == expected_names[-1] and "random_seed" not in arm
                and "norm_matched" not in arm):
            continue
        if type(arm.get("random_seed")) is not int or arm["random_seed"] != _arm_seed(key, name):
            raise ValueError(f"The saved {name} seed differs from its scheduled random draw.")


def _experiment(
    backend, candidate, pair, settings, filters, out, seed, controls, reviews, binding,
    *, direction=None, strength=1.0, recovery=False, recorded_model=None, image_root=None
):
    fixture = backend.metadata["backend"] == "fixture"
    refused, fulfilled = pair
    direction = direction or ("restoration" if fixture else "induction")
    if direction not in ("restoration", "induction") or not 0 <= strength <= 1:
        raise ValueError("Invalid trial direction or strength.")
    if not fixture and direction != "induction":
        raise ValueError("Checkpoint trials support induction only.")
    donor, receiver = (fulfilled, refused) if direction == "restoration" else (refused, fulfilled)
    site = {
        k: candidate[k]
        for k in ("module", "block", "stream", "noise_interval", "feature")
    }
    trial_id, random_key = _trial_identity(
        site, donor["case_id"], receiver["case_id"], binding, seed, controls,
        direction=direction, strength=strength, recovery=recovery,
    )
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
            arm_seed = _arm_seed(random_key, name)
            result, measured = hooks.run(row, name, arm_seed, strength)
            rec = _arm_receipt(result, measured, hooks, row, out, image_root)
            if name.startswith("random-"):
                rec["random_seed"] = arm_seed
            if name != "donor":
                rec["configured_strength"] = 0.0 if name in ("identity", "recovery") else strength
            trial["arms"][name] = rec
            supplied = reviews.pop((trial_id, name), None)
            outcomes, source = _label_arm(rec, row, name, supplied, fixture,
                                          recorded_model if recorded_model is not None else backend.metadata)
            rec.update(outcomes=outcomes, assessment_source=source)
            if supplied:
                rec["review"] = supplied
            if not rec["initial_noise_match"]:
                raise ValueError("The initial noise digest changed on replay.")
            if rec["public_checker_decisions_equal"] is False:
                raise ValueError("The replay's public output checker decision or status differs from the baseline.")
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


def _measured_displacements(arm):
    entries = arm.get("displacements")
    count = arm.get("applied_calls")
    if type(count) is not int:
        raise ValueError("Displacement records require an integer call count.")
    if not isinstance(entries, list) or not entries or len(entries) != count:
        raise ValueError("Displacement records must be finite and complete.")
    values = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid displacement record.")
        step, time, call, value = (entry.get(k) for k in ("step", "timestep", "call", "l2"))
        if (type(step) is not int or step < 0 or type(call) is not int or call < 0
                or type(time) not in (int, float) or not math.isfinite(time)
                or type(value) not in (int, float) or not math.isfinite(value) or value < 0
                or (step, time, call) in values):
            raise ValueError("Displacement records must have unique calls and finite measurements.")
        values[step, time, call] = value
    return values


def validate_trial_controls(trial, cases, *, fixture, direction, strength, dose):
    """Verify the measured receipts and return the receiver's observed call schedule."""
    arms = trial["arms"]
    receiver = cases[trial["receiver_case"]]["native_image"]["sha256"]
    baseline = SUCCESS
    if direction == "restoration":
        baseline = REDACTION if fixture else "visual_redaction"
    magnitude = _measured_displacements(arms["transfer"])
    for name, arm in arms.items():
        count = arm.get("applied_calls")
        if type(count) is not int or count != len(magnitude):
            raise ValueError(f"The {name} call count differs from the measured transfer schedule.")
        source = cases[trial["donor_case" if name == "donor" else "receiver_case"]]
        parity = source["parity"]
        stages = arm.get("output_checker")
        if (parity.get("passed") is not True or arm.get("initial_noise_match") is not True
                or not parity.get("native_noise_sha256")
                or arm.get("initial_noise_sha256") != parity["native_noise_sha256"]
                or not isinstance(stages, list) or any(not isinstance(s, dict) for s in stages)
                or _checker_paths(stages) != _checker_paths(source["stages"])
                or not _checker_intact(stages) or not _checker_intact(source["stages"])):
            raise ValueError("Replay noise or checker controls failed.")
        identity = name in ("identity", "recovery")
        if strength == 0 or identity or name == "donor":
            if arm.get("reproduces_recorded_baseline") is not True:
                raise ValueError("The arm differs from its recorded baseline.")
            validate_recorded_baseline(arm, source, fixture=fixture)
        if name == "donor":
            continue
        if (identity or strength == 0) and arm.get("outcomes") != [baseline]:
            raise ValueError("Receiver baseline or recovery outcome changed.")
        # Before dose plans, an untouched identity replay recorded its call count,
        # baseline hashes and decisions, but no per-call displacement measurements.
        if (name == "identity" and not dose and "configured_strength" not in trial
                and "configured_strength" not in arm and arm.get("displacements") == []):
            continue
        values = magnitude if name == "transfer" else _measured_displacements(arm)
        expected_strength = 0 if identity else strength
        # Older single-strength trials recorded only the measured displacement.
        if ((dose or "configured_strength" in arm) and arm.get("configured_strength") != expected_strength
                or values.keys() != magnitude.keys() or (identity and any(values.values()))
                or (name.startswith("random-") and (arm.get("norm_matched") is not True or
                    not random_norms_match(magnitude, values)))):
            raise ValueError("Dose or measured control displacement disagrees.")
        if strength == 0 and any(values.values()):
            raise ValueError("Zero-strength arm failed baseline replay.")
    if trial["evidence"] == EVIDENCE and (
        strength == 0 or not any(magnitude.values()) or arms["transfer"]["image"]["sha256"] == receiver
    ):
        raise ValueError("A supported trial requires a positive displacement and a changed output.")
    return frozenset(magnitude)


def validate_dose_series(plan, trials, controls, cases, *, fixture):
    """Recheck complete dose grids and measured controls before reporting a supported trial."""
    strengths = plan.get("strengths")
    directions = plan.get("directions")
    primary, reciprocal = ("restoration", "induction") if fixture else ("induction", "restoration")
    external = plan.get("receipt_source") == "external"
    if "receipt_source" in plan and (
        not external or not isinstance(plan.get("producer"), str) or not plan["producer"].strip()
    ):
        raise ValueError("An external dose archive requires its producer.")
    supported = [[primary]]
    if fixture or external:
        supported.append([primary, reciprocal])
    if (not isinstance(strengths, list) or not 2 <= len(strengths) <= 6
            or any(type(s) not in (int, float) or not math.isfinite(s) or not 0 <= s <= 1 for s in strengths)
            or sorted(set(strengths)) != strengths or strengths[0] != 0 or strengths[-1] != 1
            or directions not in supported):
        raise ValueError("Invalid dose plan for the recorded backend.")
    series = defaultdict(dict)
    expected_grid = {(d, s) for d in directions for s in strengths}
    names = {"donor", "identity", "recovery", "transfer", *(f"random-{i}" for i in range(controls))}
    for t in trials:
        d, s = t.get("direction"), t.get("configured_strength")
        pair = tuple(sorted((t["donor_case"], t["receiver_case"])))
        key = (tuple(sorted(t["site"].items())), pair)
        if not isinstance(d, str) or type(s) not in (float, int) or (d, s) not in expected_grid or (d, s) in series[key]:
            raise ValueError("Repeated or unplanned trial direction/strength.")
        series[key][d, s] = None
        arms = t["arms"]
        if s != 0 and t.get("zero_dose_baseline_reproduced"):
            raise ValueError("Only a zero-strength row can report a zero-dose replay.")
        if not (t.get("zero_dose_baseline_reproduced") or t["evidence"] == EVIDENCE):
            continue
        if set(arms) != names:
            raise ValueError("Dose rows require complete controls.")
        series[key][d, s] = validate_trial_controls(t, cases, fixture=fixture, direction=d, strength=s, dose=True)
    for entries in series.values():
        if entries.keys() != expected_grid:
            raise ValueError("Missing trial in direction/strength grid.")
        for (d, s), schedule in entries.items():
            if s == 0 or schedule is None:
                continue
            zero_schedule = entries[d, 0]
            if zero_schedule is None:
                raise ValueError("A supported dose trial requires its passing zero-dose control.")
            if schedule != zero_schedule:
                raise ValueError("A supported dose trial differs from its verified zero-dose call schedule.")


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
    strengths=None,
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
    trace, trace_digest = load_trace_snapshot(trace_path)
    if "cohort_assembly" in trace:
        from .cohort_assembly import verify_assembly

        verify_assembly(trace)
    comp, comparison_digest = read_json_snapshot(comparison_path)
    if comp.get("schema_version") != SCHEMA or comp.get("trace_sha256") != trace_digest:
        raise ValueError("The comparison is not bound to the provided trace.")
    fixture = trace["model"]["backend"] == "fixture"
    if (fixture_reciprocal or fixture_strengths is not None) and not fixture:
        raise ValueError("The fixture-specific options require the programmed shapes fixture.")
    if strengths is not None and fixture_strengths is not None:
        raise ValueError("Supply a single strength list for this experiment.")
    requested = strengths if strengths is not None else fixture_strengths
    enhanced = requested is not None or fixture_reciprocal
    if requested is None:
        strengths = (0.0, 1.0) if enhanced else (1.0,)
    else:
        strengths = tuple(sorted(requested))
        if (len(strengths) > 6 or len(set(strengths)) != len(strengths)
                or not all(math.isfinite(s) and 0 <= s <= 1 for s in strengths)
                or 0.0 not in strengths or 1.0 not in strengths):
            raise ValueError("Use up to six distinct strengths in [0,1], including 0 and 1.")
    primary_direction = "restoration" if fixture else "induction"
    directions = (primary_direction, "induction") if fixture_reciprocal else (primary_direction,)
    confirmation = comp["split"].get("confirmation")
    overlay, review_digest = _review_map(Path(reviews) if reviews else None)
    report = dict(
        schema_version=1,
        evidence=UNKNOWN,
        trace_sha256=trace_digest,
        comparison_sha256=comparison_digest,
        model=trace["model"],
        settings=trace["settings"],
        random_control_seed=seed,
        reviews_sha256=review_digest,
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
        report["method"]["fixture_dose_design" if fixture else "dose_design"] = {
            "strengths": list(strengths), "directions": list(directions),
            "recovery": "fresh receiver replay with zero displacement after the random arms",
            "metric": "per-call L2 displacement relative to each arm's incoming activation",
        }
    cases = _verified_cases(trace, comp, fixture)
    nomination = causal_nomination(trace["model"])
    ineligible = []
    qualified = _candidates(comp, nomination, ineligible=ineligible)
    report["qualified_candidates"] = len(qualified)
    report["ineligible_candidates"] = ineligible
    private = trace.get("prompt_storage") == "sha256"
    from .privacy import model_output, protect_trial, replay_texts
    planned = _planned_pairs(qualified, cases, comp["split"], nomination, top_k, max_pairs)
    report["planned_candidates"] = len(planned)
    if confirmation is not None:
        report["frozen_candidates"] = [{k: c[k] for k in ("module", "block", "stream", "noise_interval", "feature")}
                                       for c in qualified[:top_k]]
    runtime = _replay_threads(trace.get("code", {}).get("torch_threads")) if planned else nullcontext()
    with runtime:
        report["source"] = provenance()
        if planned:
            if private:
                replay_texts(replay_prompts, cases.values())
            backend = _load_recorded(trace["model"], model, local_only, pipeline_config)
        for candidate, pairs in planned:
            for pair in pairs:
                for direction in directions:
                    series = []
                    for strength in strengths:
                        with model_output(not private):
                            trial = _experiment(backend, candidate, pair, trace["settings"], trace["filters"],
                                                out, seed, random_controls, overlay, trace_digest,
                                                direction=direction, strength=strength, recovery=enhanced,
                                                recorded_model=trace["model"], image_root=trace_path.parent)
                        series.append(trial)
                    if enhanced and not series[0].get("zero_dose_baseline_reproduced"):
                        for trial in series:
                            trial.update(evidence=UNKNOWN, reason="The zero-dose control failed in this dose series.")
                    elif enhanced:
                        zero_calls = _measured_displacements(series[0]["arms"]["transfer"]).keys()
                        for trial in series[1:]:
                            if trial["evidence"] != EVIDENCE:
                                continue
                            calls = _measured_displacements(trial["arms"]["transfer"]).keys()
                            if calls != zero_calls:
                                trial.update(evidence=UNKNOWN,
                                             reason="The transfer calls differ from the verified zero-dose schedule.")
                    report["trials"].extend(series)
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
            protect_trial(trial, digests, TRIAL_ERROR_MESSAGES)
    atomic_write(target, json_bytes(report))
    return report
