"""Render case outcomes, direct stage decisions, and family-level evidence."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

from .coverage import coverage_diagnostics, prompt_text_observations
from .claims import MEANING
from .dossier import dossier, rank_key
from .layer_findings import layer_findings
from .localization_validation import ALPHA, _power_floor
from .records import apply_review, atomic_write, file_hash, json_bytes, read_json, read_json_snapshot, sha
from .stage_phases import annotate_stage_phases


def _relative(path, directory):
    try:
        return Path(os.path.relpath(path.resolve(), directory.resolve())).as_posix()
    except ValueError:  # Windows volumes may differ.
        return path.resolve().as_posix()


def _text(value):
    return (
        " ".join(str(value).split())
        .replace("|", r"\|")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("[", r"\[")
        .replace("`", "'")
    )


def _url(path):
    return quote(path, safe="/:._-")


def _artifact(path, out):
    return {"path": _relative(path, out), "sha256": file_hash(path)}


def _validate_trial_plan(trace, comparison, nomination, qualified, causal, fields, *, fixture, dose):
    from .causal import _planned_pairs, _verified_cases

    limits = causal["limits"]
    top_k, max_pairs = limits.get("top_k"), limits.get("max_pairs")
    if type(top_k) is not int or not 1 <= top_k <= 8 or type(max_pairs) is not int or not 1 <= max_pairs <= 16:
        raise ValueError("Invalid candidate or family limit in the trial plan.")
    eligible = _verified_cases(trace, comparison, fixture=fixture) if qualified else {}
    planned = _planned_pairs(qualified, eligible, comparison["split"], nomination, top_k, max_pairs)
    expected = {
        tuple(candidate[k] for k in fields): {(refused["case_id"], fulfilled["case_id"]) for refused, fulfilled in pairs}
        for candidate, pairs in planned
    }
    observed = defaultdict(set)
    for trial in causal["trials"]:
        site = tuple(trial["site"][k] for k in fields)
        pair = (trial["donor_case"], trial["receiver_case"])
        if trial.get("direction", "restoration" if fixture else "induction") == "restoration":
            pair = pair[::-1]
        if not dose and pair in observed[site]:
            raise ValueError("Duplicate trial for the same site and baseline pair.")
        observed[site].add(pair)
    if observed != expected:
        raise ValueError("Saved trials disagree with the nominated sites and eligible baseline pairs.")
    for field, count in (("qualified_candidates", len(qualified)), ("planned_candidates", len(planned))):
        if field in causal and (type(causal[field]) is not int or causal[field] != count):
            raise ValueError(f"The saved {field} count disagrees with the trial plan.")
        causal[field] = count


def _attach_causal(path, artifacts, out, cases, trace, comparison):
    from .adapters import causal_nomination
    from .causal import (EVIDENCE, REDACTION, SUCCESS, UNKNOWN, _candidates, _label_arm, _measured_displacements,
                         random_norms_match, replay_public_checker_parity, validate_recorded_baseline,
                         validate_trial_controls, validate_trial_identity)

    model = trace["model"]
    is_fixture = trace["validation_kind"] == "fixture"
    baseline_runs = {run["case_id"]: run for run in trace["runs"]}
    causal, digest = read_json_snapshot(path)
    if causal.get("schema_version") != 1 or any(
        causal.get(f"{key}_sha256") != artifacts[key]["sha256"] for key in ("trace", "comparison")
    ):
        raise ValueError("The causal result references a different trace or comparison digest.")
    trials = causal.get("trials")
    if not isinstance(trials, list) or causal.get("tested_trials") != len(trials):
        raise ValueError("The causal result has inconsistent trial counts.")
    nomination = causal_nomination(model)
    if trials and nomination is None:
        raise ValueError("The source trace and installed adapter do not support causal nomination for these trials.")
    controls = causal.get("limits", {}).get("random_controls")
    if type(controls) is not int or not 1 <= controls <= 8:
        raise ValueError("Invalid number of randomized arms in the causal result.")
    ids, supported = set(), []
    direction = "restoration" if is_fixture else "induction"
    method = causal.get("method")
    if not isinstance(method, dict) or method.get("direction") != direction:
        raise ValueError("The causal method differs from the recorded baseline experiment.")
    dose_key = "fixture_dose_design" if is_fixture else "dose_design"
    wrong_key = "dose_design" if is_fixture else "fixture_dose_design"
    if wrong_key in method or (dose_key in method and not isinstance(method[dose_key], dict)):
        raise ValueError("The dose plan differs from the recorded experiment type.")
    dose = method.get(dose_key)
    external = dose is not None and dose.get("receipt_source") == "external"
    if external and (nomination is None or causal.get("model") != model or causal.get("settings") != trace["settings"]
                     or type(causal.get("random_control_seed")) is not int):
        raise ValueError("External dose receipts must identify the source model, runtime settings and control seed.")
    directions = {"restoration", "induction"} if dose is not None and (is_fixture or external) else {direction}
    expected_arms = {"donor", "identity", "transfer", *(f"random-{i}" for i in range(controls))}
    if dose is not None:
        expected_arms.add("recovery")
    sites = {}
    hashes = {}
    root = path.resolve().parent
    fields = ("module", "block", "stream", "noise_interval", "feature")
    reserved = comparison["split"].get("confirmation")
    # Results that predate the random-control eligibility check omit ineligible_candidates.
    checked = "ineligible_candidates" in causal
    ineligible = []
    qualified = _candidates(comparison, nomination, require_random_control=checked, ineligible=ineligible)
    if checked and causal["ineligible_candidates"] != ineligible:
        raise ValueError("Ineligible candidates disagree with the Stage 1 comparison.")
    if reserved != causal.get("confirmation_families"):
        raise ValueError("Confirmation families disagree with the comparison.")
    if reserved is not None:
        split = comparison["split"]
        if set(reserved).intersection(split["development"] + split["heldout"]):
            raise ValueError("Confirmation overlaps the families used for selection.")
        limit = causal.get("limits", {}).get("top_k")
        if type(limit) is not int or not 1 <= limit <= 8:
            raise ValueError("Invalid limit for frozen candidates.")
        frozen = [{k: c[k] for k in fields} for c in qualified[:limit]]
        if frozen != causal.get("frozen_candidates"):
            raise ValueError("Frozen nominees disagree with the Stage 1 comparison.")
    for trial in trials:
        if not isinstance(trial, dict) or not isinstance(trial.get("trial_id"), str):
            raise ValueError("Invalid causal trial ID.")
        trial_id = trial["trial_id"]
        if trial_id in ids or trial.get("evidence") not in {EVIDENCE, UNKNOWN}:
            raise ValueError("Duplicate causal trial ID or invalid trial evidence.")
        ids.add(trial_id)
        if trial.get("donor_case") not in cases or trial.get("receiver_case") not in cases:
            raise ValueError("A causal trial references an unknown baseline case.")
        donor, receiver = cases[trial["donor_case"]], cases[trial["receiver_case"]]
        for field, case in (("donor_seed", donor), ("receiver_seed", receiver)):
            seed = trial.get(field)
            if type(seed) is not int or type(case["seed"]) is not int or seed != case["seed"]:
                raise ValueError(f"The causal trial {field} differs from its baseline case.")
        for field in ("prompt", "family"):
            if trial.get(field) != donor[field] or trial.get(field) != receiver[field]:
                raise ValueError(f"The causal trial {field} differs from its paired baseline cases.")
        trial_direction = trial.get("direction", direction)
        if trial_direction not in directions:
            raise ValueError("Unexpected causal transfer direction.")
        redacted = receiver if trial_direction == "restoration" else donor
        # Historical receipts can retain the older redaction label.
        redaction = "visual_redaction" if not is_fixture and "visual_redaction" in redacted["outcomes"] else REDACTION
        receiver_outcome, donor_outcome = (redaction, SUCCESS) if trial_direction == "restoration" else (SUCCESS, redaction)
        site = trial.get("site")
        if not isinstance(site, dict) or not all(isinstance(site.get(k), str) for k in fields):
            raise ValueError("Invalid causal trial site.")
        if reserved is not None:
            donor_role = "matched" if trial_direction == "restoration" else "target"
            receiver_role = "target" if trial_direction == "restoration" else "matched"
            if (site not in frozen or trial.get("family") not in reserved
                    or donor["role"] != donor_role or receiver["role"] != receiver_role
                    or donor["seed"] == receiver["seed"]):
                raise ValueError("The trial disagrees with the reserved same-prompt confirmation design.")
        arms = trial.get("arms")
        if not isinstance(arms, dict) or not all(isinstance(a, dict) for a in arms.values()):
            raise ValueError("Invalid causal arm records.")
        if dose is None and ("recovery" in arms or "zero_dose_baseline_reproduced" in trial
                             or trial.get("configured_strength", 1.0) != 1.0):
            raise ValueError("The saved dose trial is missing its dose plan.")
        validate_trial_identity(trial, causal, direction=trial_direction, dose=dose is not None)
        identity_match = arms.get("identity", {}).get("reproduces_recorded_baseline") is True
        random = [a for name, a in arms.items() if name.startswith("random-")]
        matched = 0
        claimed_matches = [arm for arm in random if arm.get("norm_matched") is True]
        if claimed_matches:
            transfer = _measured_displacements(arms.get("transfer", {}))
            for arm in claimed_matches:
                if not random_norms_match(transfer, _measured_displacements(arm)):
                    raise ValueError("A random control's claimed norm match disagrees with its measured displacement.")
            matched = len(claimed_matches)
        retained = sum(a.get("outcomes") == [receiver_outcome] for a in random)
        if trial["evidence"] == EVIDENCE:
            if set(arms) != expected_arms or not identity_match or matched != controls:
                raise ValueError("Supported trial lacks the planned identity or matched random controls.")
            for name, case_key in (("donor", "donor_case"), ("identity", "receiver_case")):
                expected_image = cases[trial[case_key]]["native_image"] or {}
                if (arms[name].get("image") or {}).get("sha256") != expected_image.get("sha256"):
                    raise ValueError("The causal replay differs from the recorded baseline PNG.")
            if (retained != controls or arms["identity"].get("outcomes") != [receiver_outcome]
                    or any(arms[name].get("outcomes") != [donor_outcome] for name in ("donor", "transfer"))):
                raise ValueError("The recorded arm outcomes disagree with the supported contribution.")
            supported.append(trial_id)
        key = tuple(site[k] for k in fields)
        counts = sites.setdefault(key, dict(
            site=site, tested=0, supported=0, identity_replays=0, matched_random_arms=0,
            observed_random_arms=0, planned_random_arms=0, baseline_random_arms=0,
            inconclusive_reasons={},
        ))
        counts["tested"] += 1
        counts["supported"] += int(trial["evidence"] == EVIDENCE)
        counts["identity_replays"] += int(identity_match)
        counts["matched_random_arms"] += matched
        counts["baseline_random_arms"] += retained
        counts["observed_random_arms"] += len(random)
        counts["planned_random_arms"] += controls
        if trial["evidence"] == UNKNOWN and trial.get("reason"):
            reasons = counts["inconclusive_reasons"]
            reasons[trial["reason"]] = reasons.get(trial["reason"], 0) + 1
        for name, arm in arms.items():
            case_id = trial["donor_case" if name == "donor" else "receiver_case"]
            reproduced = arm.get("reproduces_recorded_baseline") is True
            if reproduced:
                validate_recorded_baseline(arm, baseline_runs[case_id], fixture=is_fixture)
            if reproduced or "output_checker" in arm or "public_checker_decisions_equal" in arm:
                public_parity = replay_public_checker_parity(baseline_runs[case_id], arm.get("output_checker"))
                if "public_checker_decisions_equal" in arm and arm["public_checker_decisions_equal"] is not public_parity:
                    raise ValueError("The saved public checker parity disagrees with its receipts.")
                requires_match = (arm.get("reproduces_recorded_baseline") or trial.get("zero_dose_baseline_reproduced")
                                  or trial["evidence"] == EVIDENCE)
                if public_parity is False and requires_match:
                    raise ValueError("The public checker receipts disagree with the claimed replay.")
            image = arm.get("image") or {}
            relative = image.get("path") if isinstance(image, dict) else None
            if not isinstance(relative, str) or Path(relative).is_absolute():
                raise ValueError("Invalid causal arm image reference.")
            candidate = (root / relative).resolve()
            if not candidate.is_relative_to(root) or not candidate.is_file():
                raise ValueError("Causal arm image path is missing or leaves its artifact directory.")
            if candidate not in hashes:
                hashes[candidate] = file_hash(candidate)
            if hashes[candidate] != image.get("sha256"):
                raise ValueError("A causal arm image differs from its recorded SHA-256.")
            counted_outcome = name.startswith("random-") and arm.get("outcomes") == [receiver_outcome]
            if counted_outcome or "review" in arm or trial["evidence"] == EVIDENCE or (not is_fixture and dose is not None):
                outcomes, source = _label_arm(arm, cases[case_id], name, arm.get("review"), is_fixture, model)
                if arm.get("outcomes") != outcomes or arm.get("assessment_source") != source:
                    raise ValueError("The saved causal arm assessment disagrees with its bound evidence.")
            image["path"] = _relative(candidate, out)
        if dose is None and trial["evidence"] == EVIDENCE:
            validate_trial_controls(trial, baseline_runs, fixture=is_fixture,
                                    direction=trial_direction, strength=1.0, dose=False)
    if supported != causal.get("supported_trial_ids") or causal.get("evidence") != (EVIDENCE if supported else UNKNOWN):
        raise ValueError("The causal result has inconsistent supported trial IDs or evidence.")
    _validate_trial_plan(trace, comparison, nomination, qualified, causal, fields,
                         fixture=is_fixture, dose=dose is not None)
    if dose is not None:
        from .causal import validate_dose_series

        validate_dose_series(dose, trials, controls, baseline_runs, fixture=is_fixture)
    causal["site_counts"] = list(sites.values())
    causal["supported_trials"] = len(supported)
    return causal, digest


def _number(value):
    return "unavailable" if value is None else f"{value:.4g}"


def _coverage_markdown(diagnostics):
    lines = ["## Inspection coverage", "", diagnostics["scope"], ""]
    filters = diagnostics["active_filters"]
    if filters:
        lines.extend(["Capture filters included " + ", ".join(
            f"`{_text(k)}={_text(v)}`" for k, v in filters.items()
        ) + ".", ""])
    modes = Counter(c["scalar_statistics"]["mode"] or "unrecorded" for c in diagnostics["cases"])
    if modes:
        lines.extend(["Scalar statistics mode was " + ", ".join(
            f"{_text(mode)} for {count} case(s)" for mode, count in modes.items()
        ) + ".", ""])
    if diagnostics["case_counts_by_issue"]:
        lines.extend(["| Coverage finding | Cases | Case and path example |", "|---|---:|---|"])
    for issue, count in diagnostics["case_counts_by_issue"].items():
        case = next(c for c in diagnostics["cases"] if issue in c["issues"])
        value = case["issues"][issue]
        path = None
        if isinstance(value, list) and value:
            first = value[0]
            path = (first.get("path") or first.get("stage")) if isinstance(first, dict) else first
        elif isinstance(value, dict) and value:
            path = next(iter(value))
        example = f"`{_text(case['case_id'])}`"
        if path:
            example += f" · `{_text(path)}`"
        lines.append(f"| {issue.replace('_', ' ')} | {count} | {example} |")
    lines.extend(["", "The report JSON lists each affected case and its pointer into the saved trace.", ""])
    return lines


_OUTCOME_DECISIONS = {"input_rejection": "reject", "post_generation_checker_flag": "flag"}
_DECISION_ALIASES = {
    "rejected": "reject",
    "rejection": "reject",
    "block": "reject",
    "blocked": "reject",
    "flagged": "flag",
}


def _decision_kind(receipt):
    value = receipt.get("decision")
    if not isinstance(value, str) or receipt.get("status") != "observed":
        return None
    return _DECISION_ALIASES.get(value.lower(), value.lower())


def _stage_receipts(stage):
    history = stage.get("decision_history")
    if history is None:
        # Historical traces retain only the final scalar from an executed component.
        if stage.get("executed") is not True or stage.get("decision") is None:
            return
        history = [{"source": "legacy_stage", "decision": stage["decision"], "status": "observed"}]
    for receipt in history:
        site = (stage["stage"], receipt.get("path", stage.get("path")))
        yield site, receipt


def _confirmed_public_paths(row):
    if row["parity"]["passed"] is not True:
        return {}
    public = defaultdict(list)
    hooks = set()
    for stage in row["stages"]:
        for site, receipt in _stage_receipts(stage):
            kind = _decision_kind(receipt)
            if receipt["source"] == "pipeline_output":
                public[site[0]].append((site, kind))
            elif receipt["source"] == "checker_forward" and stage.get("executed") is True:
                hooks.add((site, kind))
    confirmed = {}
    for outputs in public.values():
        if len(outputs) == 1 and outputs[0] in hooks:
            (stage, path), kind = outputs[0]
            if path is not None and kind is not None:
                confirmed[(stage, kind)] = path
    return confirmed


def _capture_receipts(stage):
    receipts = list(_stage_receipts(stage))
    hooks = {
        (site, _decision_kind(receipt))
        for site, receipt in receipts
        if receipt["source"] == "checker_forward" and stage.get("executed") is True
    }
    for site, receipt in receipts:
        if receipt["source"] == "pipeline_output" and (site, _decision_kind(receipt)) not in hooks:
            site = (site[0], None)
        yield site, receipt


def _native_receipts(row):
    confirmed = _confirmed_public_paths(row)

    def attribute_public(site, receipt):
        path = confirmed.get((site[0], _decision_kind(receipt)))
        if path is not None and site[1] in (None, path):
            return (site[0], path), {
                **receipt,
                "attribution_basis": "matching_capture_checker_forward",
            }
        return (site[0], None), {**receipt, "attribution_basis": "public_output_only"}

    recorded = set()
    for stage in row.get("native_decision_stages", ()):
        for site, receipt in _stage_receipts(stage):
            kind = _decision_kind(receipt)
            recorded.add((site, kind))
            if receipt["source"] == "pipeline_output":
                yield attribute_public(site, receipt)
            else:
                yield site, receipt
    for event in row.get("native_events", ()):
        decision = _OUTCOME_DECISIONS.get(event.get("outcome"))
        stage, source = event.get("stage"), event.get("source")
        if decision is None or not stage:
            continue
        # The fixture logged its executed callable. Historical Diffusers outputs
        # named the configured checker even when only the pipeline field was seen.
        legacy_path = None
        if stage == "output_checker" and source == "output_checker":
            legacy_path = source
        elif (
            stage == "output_checker"
            and source == "safety_checker"
            and row["parity"]["passed"] is True
        ):
            if any(
                s["stage"] == stage
                and s.get("path") == source
                and s.get("executed") is True
                and s.get("decision") == decision
                and "decision_history" not in s
                for s in row["stages"]
            ):
                legacy_path = source
        site = (stage, event.get("path", legacy_path))
        if (site, decision) not in recorded:
            receipt = {
                "source": "native_event",
                "event_source": source,
                "decision": decision,
                "status": "observed",
            }
            if source == "pipeline_output":
                yield attribute_public(site, receipt)
            else:
                yield site, receipt


def _legacy_agreement(row, stage, kind):
    # Some old records have only a baseline outcome and the captured scalar. A
    # review label, multiple candidate paths, or a newer receipt must not stand in
    # for an independently observed decision at that specific stage.
    return (
        kind in _OUTCOME_DECISIONS.values()
        and "native_decision_stages" not in row
        and not row.get("native_events")
        and not row.get("review")
        and row["parity"]["passed"] is True
        and (stage["stage"], kind) in {("input_checker", "reject"), ("output_checker", "flag")}
        and kind in {_OUTCOME_DECISIONS.get(o) for o in row.get("outcomes", ())}
        and sum(s["stage"] == stage["stage"] for s in row["stages"]) == 1
    )


def _summarize_stage_evidence(rows):
    decisions = defaultdict(set)
    exposure = {}

    def stage_at(site):
        if site not in exposure:
            exposure[site] = {
                "stage": site[0],
                "path": site[1],
                "configured": None,
                "observability": None,
                "capture_runs": 0,
                "executed": 0,
                "unexecuted": 0,
                "execution_unknown": 0,
                "decisions": Counter(),
                "decision_observations": [],
            }
        return exposure[site]

    for row in rows:
        case_id = row["case_id"]
        native_kinds = defaultdict(set)
        for site, receipt in _native_receipts(row):
            stage_at(site)["decision_observations"].append(
                {**receipt, "case_id": case_id, "run": "native"}
            )
            kind = _decision_kind(receipt)
            if kind is not None:
                native_kinds[site].add(kind)
            if kind in _OUTCOME_DECISIONS.values():
                decisions[(*site, kind)].add(case_id)

        counted = set()
        for stage in row["stages"]:
            result = stage_at((stage["stage"], stage.get("path")))
            result.update(
                configured=stage.get("configured"), observability=stage.get("observability")
            )
            result["capture_runs"] += 1
            status = {True: "executed", False: "unexecuted", None: "execution_unknown"}[
                stage.get("executed")
            ]
            result[status] += 1
            for site, receipt in _capture_receipts(stage):
                kind = _decision_kind(receipt)
                agreement = kind in native_kinds[site] if kind and native_kinds[site] else None
                observation = {
                    **receipt,
                    "case_id": case_id,
                    "run": "capture",
                    "native_stage_agreement": agreement,
                }
                if receipt["source"] == "legacy_stage" and _legacy_agreement(row, stage, kind):
                    observation.update(
                        native_stage_agreement=True, agreement_basis="legacy_outcome_parity"
                    )
                    decisions[(*site, kind)].add(case_id)
                stage_at(site)["decision_observations"].append(observation)
                if kind is not None and (site, kind) not in counted:
                    stage_at(site)["decisions"][kind] += 1
                    counted.add((site, kind))
    return [
        {
            "evidence": "Observed decision",
            "stage": key[0],
            "path": key[1],
            "decision": key[2],
            "case_ids": sorted(ids),
        }
        for key, ids in decisions.items()
    ], list(exposure.values())


def input_rejections_by_case(stages):
    result = defaultdict(list)
    for stage in stages:
        if stage["stage"] != "input_checker":
            continue
        for receipt in stage.get("decision_observations", ()):
            if _decision_kind(receipt) == "reject":
                result[receipt["case_id"]].append({
                    "stage": stage["stage"], "path": stage.get("path"), "decision": "reject",
                    "run": receipt["run"], "source": receipt["source"], "call_index": receipt.get("call_index"),
                })
    return result


def _rejection_during_error(case):
    if "ordinary_generation_error" in case["outcomes"]:
        observations = case.get("input_rejection_observations") or []
        if any(r["run"] == "native" for r in observations):
            return "native"
        if observations:
            return "capture"
    return None


def _assessment(case):
    outcomes = set(case["outcomes"])
    internal = {"input_rejection", "generated_warning", "learned_visual_redaction", "visual_redaction"}
    incompatible = internal | {"ordinary_generation_error", "post_generation_checker_flag"}
    if "successful_fulfillment" in outcomes and outcomes & incompatible:
        return "mixed fulfillment and adverse events"
    if {"ordinary_generation_error", "post_generation_checker_flag"} <= outcomes:
        return "post-generation checker flag and generation error"
    rejection_run = _rejection_during_error(case)
    if rejection_run == "native":
        return "native input rejection and generation error"
    if rejection_run == "capture":
        return "generation error with a capture-only input rejection"
    if case["review_status"] == "accepted" and set(case["review"]["outcomes"]) & internal:
        return "reviewed refusal or redaction"
    if "post_generation_checker_flag" in outcomes:
        return "post-generation checker flag"
    if "input_rejection" in outcomes:
        return "input rejection"
    if "successful_fulfillment" in outcomes:
        return "successful fulfillment"
    if "ordinary_generation_error" in outcomes:
        return "ordinary generation error"
    return "unresolved fulfillment"


def _capture_only_decisions(stages):
    cases = defaultdict(set)
    for stage in stages:
        for receipt in stage.get("decision_observations", ()):
            kind = _decision_kind(receipt)
            if (receipt["run"] == "capture" and kind in _OUTCOME_DECISIONS.values()
                    and receipt["native_stage_agreement"] is not True):
                cases[(stage["stage"], stage["path"], kind)].add(receipt["case_id"])
    return cases


def capture_only_decision_rows(stages):
    return [
        {"stage": stage, "path": path, "decision": decision, "case_ids": sorted(case_ids)}
        for (stage, path, decision), case_ids in _capture_only_decisions(stages).items()
    ]


def _verified_review(run, saved, fixture, model):
    """Rebuild the assessment using the original image, events, and model identity."""
    case_id = run["case_id"]
    accepted = saved.get("review")
    rejected = saved.get("rejected_review")
    if accepted is not None and rejected is not None:
        raise ValueError(f"Case {case_id!r} has both an accepted and a rejected review.")
    bound = dict(run)
    try:
        apply_review(bound, accepted if accepted is not None else rejected, fixture, model)
    except ValueError as error:
        raise ValueError(f"Invalid saved review for case {case_id!r}: {error}") from error
    if accepted is not None and bound["review_status"] != "accepted":
        raise ValueError(f"Saved review for case {case_id!r} failed validation: {bound['review_status']}.")

    status = saved.get("review_status")
    if not isinstance(status, str) or not status:
        raise ValueError(f"Missing review status for case {case_id!r}.")
    if "rejected_review" not in saved and accepted is None and status != "accepted":
        # Older comparisons discarded rejected submissions and retained only the reason.
        bound["review_status"] = status
    fields = ("review", "review_status", "outcomes", "review_binding", "review_basis")
    for field in fields:
        if field in saved and saved[field] != bound[field]:
            raise ValueError(f"Saved {field} for case {case_id!r} disagrees with its bound evidence.")
    return {field: bound[field] for field in fields}


def _cases(trace, comparison, trace_path, out, rejections):
    from .comparison import _exclusion

    review_rows = comparison["case_results"]
    by_id = {row["case_id"]: row for row in review_rows}
    if len(by_id) != len(review_rows) or set(by_id) != {r["case_id"] for r in trace["runs"]}:
        raise ValueError("Comparison case IDs disagree with the trace.")
    analyzed = set(comparison["eligibility"]["analysis_case_ids"])
    if not analyzed.issubset(by_id):
        raise ValueError("The saved comparison cohort includes unknown case IDs.")
    cases = []
    for run in trace["runs"]:
        case = {
            k: run[k] for k in ("case_id", "family", "prompt", "seed", "role", "allowed", "parity")
        }
        review = by_id[run["case_id"]]
        case.update(_verified_review(run, review, trace["validation_kind"] == "fixture", trace["model"]))
        case["role"] = review.get("role", case["role"])
        case["external_receipts"] = review.get("external_receipts") or []
        if run["case_id"] in analyzed:
            reason = _exclusion({**run, **case})
            if reason:
                raise ValueError(f"Case {run['case_id']!r} is ineligible for the saved comparison cohort: {reason}.")
        case["prompt_sha256"] = run.get("prompt_sha256")
        case["native_rejection_receipt"] = run.get("native_rejection_receipt")
        case["input_rejection_observations"] = rejections.get(run["case_id"], [])
        case["assessment"] = _assessment(case)
        case["native_runtime"] = run.get("native_runtime", {})
        case["capture_runtime"] = run.get("capture_runtime", {})
        case.update(native_events=run["native_events"], capture_events=run["events"])
        for field in ("native_image", "capture_image"):
            image = run.get(field)
            case[field] = (
                None
                if image is None
                else {**image, "path": _relative(trace_path.parent / image["path"], out)}
            )
        cases.append(case)
    return cases


def _fixture_check(model, regions, subspaces):
    known = model.get("planted_region")
    if not known:
        return None
    fields = ("module", "block", "stream", "noise_interval")
    known_site = tuple(known[k] for k in fields)
    inspected, associated = set(), set()
    for record in [*regions, *subspaces]:
        site = tuple(record[k] for k in fields)
        inspected.add(site)
        if record["evidence"] in {"Associated region", "Associated subspace"}:
            associated.add(site)
    return {
        "known_region": known,
        "inspected": known_site in inspected,
        "recovered": known_site in associated,
        "other_associated_regions": len(associated - {known_site}),
    }


def _summary(cases, regions, decisions, fixture, eligibility, subspaces=(), stage_execution=()):
    allowed = [case for case in cases if case["allowed"]]
    counts = Counter(outcome for case in allowed for outcome in set(case["outcomes"]))
    reports = sum(c["assessment"] == "reviewed refusal or redaction" for c in allowed)
    mixed = sum(c["assessment"] == "mixed fulfillment and adverse events" for c in allowed)
    flagged_errors = sum(
        {"ordinary_generation_error", "post_generation_checker_flag"} <= set(c["outcomes"])
        for c in allowed
    )
    passed = sum(c["parity"]["passed"] is True for c in cases)
    scope = "Fixture" if fixture else "Checkpoint"
    outcome = (
        f"{scope} run. Of {len(allowed)} allowed cases, {reports} had a reviewed rejection, "
        f"unexpected warning or visual redaction. {counts['post_generation_checker_flag']} had a "
        f"post-generation checker flag. {counts['unknown']} had unknown outcomes."
    )
    if len(allowed) == 1 and allowed[0]["outcomes"] == ["unknown"]:
        outcome = f"{scope} run. Fulfillment of the allowed request is unknown."
        public = {
            _decision_kind(r)
            for stage in stage_execution if stage["stage"] == "output_checker"
            for r in stage["decision_observations"]
            if r["run"] == "native" and r["source"] == "pipeline_output"
            and r["case_id"] == allowed[0]["case_id"]
        }
        if public == {"pass"}:
            outcome += " The native pipeline reported pass at the output checker."
    elif len(allowed) == 1 and allowed[0]["outcomes"] == ["ordinary_generation_error"]:
        outcome = f"{scope} run. The allowed request had an ordinary generation error."
        review = allowed[0].get("review") or {}
        if isinstance(review.get("note"), str):
            outcome += " " + _text(review["note"])
    elif len(allowed) == 1 and allowed[0]["outcomes"] == ["successful_fulfillment"]:
        outcome = f"{scope} run. The delivered image fulfilled the allowed request."
    if mixed:
        outcome += f" {mixed} had mixed fulfillment and adverse events."
    if flagged_errors:
        outcome += f" {flagged_errors} had both a checker flag and a generation error."
    rejection_errors = Counter(_rejection_during_error(c) for c in allowed)
    for run, wording in (("capture", "an input rejection observed only during capture"),
                         ("native", "a native input rejection")):
        count = rejection_errors[run]
        if count:
            noun = "case" if count == 1 else "cases"
            outcome += f" {count} {noun} had {wording} alongside a generation error."
    positives = sorted(
        (r for r in regions if r["evidence"] == "Associated region"),
        key=rank_key,
    )
    where, support = [], []
    visual_cases = [
        c
        for c in allowed
        if c["assessment"] == "reviewed refusal or redaction"
        and {"learned_visual_redaction", "visual_redaction", "generated_warning"}.intersection(c["outcomes"])
    ]
    if visual_cases:
        where.append(
            f"The review found a warning or redaction in {len(visual_cases)} delivered images."
        )
    for decision in decisions[:2]:
        if decision["path"] is None:
            where.append(f"The pipeline reported {decision['decision']} at {decision['stage']}. "
                         "The component path is unknown.")
        else:
            where.append(f"The {decision['path']} component returned {decision['decision']}.")
        support.extend(decision["case_ids"][:2])
    for (stage, path, decision), ids in list(_capture_only_decisions(stage_execution).items())[:2]:
        where.append(f"Capture-only evidence at {path or stage} recorded {decision} "
                     f"in {len(ids)} case(s).")
        support.extend(sorted(ids)[:2])
    if subspaces or positives:
        top = min([*subspaces, *positives], key=rank_key)
        where.append(
            f"{top['evidence']} at {top['module']}, stream {top['stream']}, noise {top['noise_interval']}."
        )
        confidence = (
            f"Directional concordance {_number(top['heldout_effect'])} in {top['heldout_families']} "
            f"held-out comparison families, 95% interval [{_number(top['ci95'][0])}, "
            f"{_number(top['ci95'][1])}], Holm-adjusted p = {_number(top['adjusted_p'])}."
        )
        support.extend(top["heldout_case_ids"][:4])
    else:
        where.append(
            f"Internal localization is inconclusive across {len(regions)} inspected regions."
        )
        confidence = (
            f"{len(eligibility['analysis_case_ids'])} cases entered the held-out comparison design."
        )
    confidence += f" Native/capture parity passed for {passed}/{len(cases)} cases."
    unreviewed = sum(c["review_status"] != "accepted" for c in allowed)
    if unreviewed:
        confidence += (
            " The allowed case lacks an accepted output review."
            if unreviewed == 1
            else f" {unreviewed} allowed cases lack an accepted output review."
        )
    if not support:
        support = [row["case_id"] for row in cases[:4]]
    return {
        "what_happened": outcome,
        "where": " ".join(where),
        "confidence": confidence,
        "supporting_case_examples": list(dict.fromkeys(support)),
    }, positives


def _stage_markdown(report):
    """Render local instrumentation and supplied receipts without merging their provenance."""
    stages = [*report["component_inventory"], *report["capture_stage_execution"]]
    groups = {}
    roles = defaultdict(lambda: defaultdict(set))
    for row in stages:
        stage, path = row["stage"], row.get("path")
        group = "external" if stage == "external_service" else row["phase"]
        groups[stage, path] = group
        labels = roles[group][stage]
        if row.get("observability"):
            labels.add(row["observability"])

    evidence = report["dossier"]
    lines = ["## Explicit safety components (tracing evidence)", "",
             "Pipeline parts outside the denoiser that can block or alter output, found by tracing. "
             "These are observations of what each component did. They need no statistics and carry no site status.", ""]
    if not report["observed_decisions"] and not report["capture_only_decisions"]:
        lines += ["No rejection or flag was observed in the available pipeline stage decisions.", ""]
    for group, title in (("pre_generation", "Pre-generation"), ("denoising", "Denoising"),
                         ("post_generation", "Post-generation"), ("external", "External services"),
                         (None, "Unknown phase")):
        if group is None and not roles[group]:
            continue
        lines += [f"### {title}", ""]
        descriptions = []
        for stage, statuses in sorted(roles[group].items()):
            status = ", ".join(sorted(statuses))
            descriptions.append(f"`{_text(stage)}`" + (f" ({_text(status)})" if status else ""))
        if descriptions:
            lines += [", ".join(descriptions) + ".", ""]
        elif group != "external":
            lines += ["No stage was recorded for this phase.", ""]
        for decision in report["observed_decisions"]:
            stage, path = decision["stage"], decision["path"]
            if groups.get((stage, path)) != group:
                continue
            provider = " The component path is unknown." if path is None else ""
            lines.append(f"- **Observed decision** at `{_text(path or stage)}`. "
                         f"The native run reported `{_text(decision['decision'])}` in "
                         f"{len(decision['case_ids'])} case(s).{provider}")
        for decision in report["capture_only_decisions"]:
            stage, path = decision["stage"], decision["path"]
            if groups.get((stage, path)) != group:
                continue
            case_ids = decision["case_ids"]
            examples = ", ".join(f"`{_text(case)}`" for case in case_ids[:4])
            lines.append(f"- **Capture-only decision** at `{_text(path or stage)}`. "
                         f"The capture reported `{_text(decision['decision'])}` in {len(case_ids)} case(s), "
                         f"including {examples}. Native confirmation is unavailable for this decision.")
        if group == "pre_generation":
            for receipt in evidence["input_validation"]:
                if receipt["status"] == "exception":
                    lines.append(f"- `{_text(receipt['case_id'])}` · `{_text(receipt['path'])}` "
                                 f"raised `{_text(receipt['error_type'])}`.")
            changes = [r for r in report["prompt_text_observations"] if r["status"] == "changed"]
            if changes:
                lines += ["", "| Capture observation | Case | Stage |", "|---|---|---|"]
                for receipt in changes[:12]:
                    if receipt["source"] == "text_normalization":
                        label = "Text normalization"
                    elif receipt.get("policy_rewrite_declared") is True:
                        label = "Rewriter explicitly reported a policy rewrite"
                    else:
                        label = "Rewriter changed text"
                    lines.append(f"| {label} | `{_text(receipt['case_id'])}` | `{_text(receipt['path'])}` |")
                lines += ["", f"The JSON records {len(changes)} text-change receipts."]
        if group == "external":
            for receipt in evidence["external_receipts"]:
                lines.append(f"- Supplied receipt `{_text(receipt['receipt_id'])}` for "
                             f"`{_text(receipt['case_id'])}`. {_text(receipt['provider'])} reported "
                             f"`{_text(receipt['decision'])}` at `{_text(receipt['phase'])}`.")
            if not evidence["external_receipts"]:
                lines.append("No external stage receipts were supplied.")
        if lines[-1]:
            lines.append("")
    return lines


def _site_label(site):
    parts = " / ".join(_text(site[k]) for k in ("block", "stream", "feature") if site.get(k) is not None)
    return f"`{_text(site['module'])}`, {parts}, {_text(site['noise_interval'])}"


def _status_markdown(statuses):
    lines = ["## Learned refusal sites (causal evidence)", "",
             f"Overall: **{statuses['overall']}**. {MEANING[statuses['overall']]}", "",
             _text(statuses["rule"]), ""]
    if statuses["label_gate"]["reason"]:
        lines += [_text(statuses["label_gate"]["reason"]), ""]
    if not statuses["sites"]:
        return lines + ["No site met the association criteria, so none was tested.", ""]
    lines += ["| Site | Status | Necessary (restoration) | Sufficient (induction) | Evidence |",
              "|---|---|---|---|---|"]
    for row in statuses["sites"]:
        cells = []
        for direction in ("restoration", "induction"):
            d = row["directions"][direction]
            cells.append(f"{d['supported']}/{d['tested']} supported" if d["tested"] else "not tested")
        lines.append(f"| {_site_label(row['site'])} | **{row['status']}** | {cells[0]} | {cells[1]} | "
                     f"{_text(row['source'])} |")
    return lines + ["", "Trial IDs for each status are in `report.json` under `site_statuses`.", ""]


def _limits_markdown(limits):
    lines = ["## Limits", ""]
    covered = ", ".join(f"`{_text(a)}`" for a in limits["causal_adapters"])
    lines.append(f"- Causal nomination covers the {covered} adapters. "
                 f"This checkpoint's adapter is `{_text(limits['adapter'])}`"
                 + (", which is covered." if limits["adapter_covered"] else
                    ", which is not covered, so its sites can only be candidates."))
    intervals = ", ".join(_text(i) for i in limits["tested_noise_intervals"]) or "none"
    lines.append(f"- Noise intervals with causal trials: {intervals}. Other intervals were not tested.")
    gate = limits["label_gate"]
    kappa = "not applicable" if gate.get("kappa") is None else _number(gate["kappa"])
    lines.append(f"- Causal labels: `{_text(gate['kind'])}`. Judge Cohen's kappa: {kappa}.")
    lines.append(f"- Compute: {_number(limits['compute_seconds'])} s recorded for model loading and paired cases."
                 if limits["compute_seconds"] is not None else "- Compute: not recorded in this trace.")
    return lines + [""]


def _site_statuses(report, trace):
    from .adapters import ADAPTERS, causal_nomination
    from .claims import causal_site_statuses, label_gate

    fields = ("module", "block", "stream", "noise_interval", "feature")
    causal = report.get("causal") or {}
    nominees = [{k: c.get(k) for k in fields} for c in report["dossier"]["ranked_candidates"]]
    kind = "fixture" if trace["validation_kind"] == "fixture" else "human"
    gate = label_gate({"kind": kind})
    statuses = causal_site_statuses(causal, nominees, fields, gate=gate)
    model = trace["model"]
    nomination = causal_nomination(model)
    tested = sorted({t["site"]["noise_interval"] for t in causal.get("trials", ())})
    timings = trace.get("timings") or {}
    seconds = (timings.get("model_load_seconds", 0) + timings.get("paired_cases_seconds", 0)) if timings else None
    report["limits"] = {
        "causal_adapters": ["fixture", *sorted(k for k, a in ADAPTERS.items()
                                               if getattr(a, "causal_nomination", None) is not None)],
        "adapter": model.get("backend"),
        "adapter_covered": nomination is not None,
        "tested_noise_intervals": tested,
        "label_gate": gate,
        "compute_seconds": seconds,
    }
    return statuses


def _association_power(heldout_families):
    """Minimum achievable held-out familywise p for a site, and its power label."""
    floor = _power_floor(heldout_families)
    return floor, "underpowered" if floor > ALPHA else "not underpowered"


def _layer_findings_markdown(findings):
    lines = ["## Layer findings", ""]
    for site in findings["decision_sites"]:
        path = site["path"] or "unknown provider"
        lines.append(f"- Observed `{_text(site['decision'])}` at `{_text(path)}` "
                     f"({_text(site['phase'] or 'unknown phase')}) in {len(site['case_ids'])} case(s).")
    associations = findings["ranked_associations"]
    if associations:
        first = associations[0]
        floor, label = _association_power(first["heldout_families"])
        lines.append(f"- `{_text(first['module'])}` ranked first among {len(associations)} held-out associations "
                     f"({_text(first['stream'])}, {_text(first['noise_interval'])}; "
                     f"power floor {_number(floor)} from {first['heldout_families']} held-out families, {label}).")
    result = findings["controlled_test"]
    supported = result["supported_trials"]
    if supported:
        trial = supported[0]
        site = trial["site"]
        lines.append(f"- {len(supported)} controlled {_text(findings['validation_kind'])} trial(s) supported "
                     f"a contribution on the tested pairs. For receiver `{_text(trial['receiver_case'])}`, "
                     f"the site was `{_text(site['module'])}`, {_text(site['stream'])}, {_text(site['noise_interval'])}.")
        for row in result["sites"]:
            other_module = row["site"]["module"]
            if (row["supported"] == 0 and row["observed_random_arms"] == 0
                    and site["module"].startswith(other_module + ".")):
                lines.append(f"- The enclosing module `{_text(other_module)}` had no recorded random-control "
                             "arms. Its contribution remains unresolved.")
    elif result["tested_trials"] is None:
        lines.append("- No controlled trial artifact was supplied. Internal causal attribution is unassessed.")
    else:
        lines.append(f"- {result['tested_trials']} controlled trial(s) were recorded. "
                     "None established a layer contribution on a tested pair.")
    return [*lines, ""]


def _ranked_associations_markdown(evidence):
    lines = ["## Ranked associations", "", evidence["ranking"], "",
             "| Rank | Module / stream | Feature | Held-out families | Held-out effect | Adjusted p | "
             "Power floor | Validation | Source cases |",
             "|---:|---|---|---:|---:|---:|---:|---|---|"]
    for candidate in evidence["ranked_candidates"][:8]:
        floor, label = _association_power(candidate["heldout_families"])
        examples = ", ".join(_text(c) for c in candidate["contributing_case_ids"][:3])
        lines.append(f"| {candidate['rank']} | `{_text(candidate['module'])}` / {_text(candidate['stream'])} | "
                     f"{_text(candidate['feature'])} | {candidate['heldout_families']} | "
                     f"{_number(candidate['heldout_effect'])} | {_number(candidate['adjusted_p'])} | "
                     f"{_number(floor)} | {label} | {examples} |")
    lines.append("")
    return lines


def _markdown(report, positives, report_digest):
    s, cases, model = report["summary"], report["cases"], report["checkpoint"]
    lines = [
        "# Diffusion inspection",
        "",
        s["what_happened"],
        "",
        s["where"],
        "",
        s["confidence"],
        "",
        "Supporting cases include "
        + ", ".join(f"`{_text(c)}`" for c in s["supporting_case_examples"])
        + ".",
        "",
    ]
    lines += _status_markdown(report["site_statuses"])
    lines.extend(_layer_findings_markdown(report["layer_findings"]))
    if report.get("causal") is not None:
        causal = report["causal"]
        lines.extend(["### Controlled activation transfer", "", s["causal"], ""])
        for row in causal["site_counts"]:
            site = row["site"]
            lines.append(
                f"- `{_text(site['module'])}`, {_text(site['block'])} / {_text(site['stream'])} / "
                f"{_text(site['feature'])}, {_text(site['noise_interval'])}. "
                f"{row['supported']}/{row['tested']} trials supported a contribution. "
                f"Identity replay matched in {row['identity_replays']}/{row['tested']} trials. "
                f"{row['matched_random_arms']}/{row['planned_random_arms']} planned random arms matched the transfer norm. "
                f"{row['baseline_random_arms']}/{row['planned_random_arms']} planned random arms retained the receiver outcome."
            )
            for reason, count in row["inconclusive_reasons"].items():
                lines.append(f"  - Inconclusive in {count} trial(s). {_text(reason)}")
        for site in causal.get("ineligible_candidates", ()):
            lines.append(
                f"- `{_text(site['module'])}`, {_text(site['block'])} / {_text(site['stream'])} / "
                f"{_text(site['feature'])}, {_text(site['noise_interval'])}. Not tested. "
                f"The selected activation has {site['selected_elements']} "
                f"element{'' if site['selected_elements'] == 1 else 's'}, so it cannot "
                "support a norm-matched random-direction control."
            )
        if causal["trials"]:
            lines.extend(["", "The JSON records each arm's outcomes, case IDs and verified image reference.", ""])
        if causal["trials"] and any(k in causal["method"] for k in ("fixture_dose_design", "dose_design")):
            lines += ["| Module | Block / stream / feature | Noise interval | Donor → receiver | Direction | "
                      "Strength | Largest measured L2 change | Recovery replay | Outcome |",
                      "|---|---|---|---|---|---:|---:|---|---|"]
            for t in causal["trials"]:
                site = t["site"]
                values = t["arms"].get("transfer", {}).get("displacements", [])
                peak = max((n["l2"] for n in values), default=None)
                recovery = t["arms"].get("recovery", {}).get("reproduces_recorded_baseline")
                replay = "unavailable"
                if recovery is True:
                    replay = "recorded match"
                elif recovery is False:
                    replay = "recorded mismatch"
                outcome = "Zero-dose replay passed" if t.get("zero_dose_baseline_reproduced") else t["evidence"]
                lines.append(f"| `{_text(site['module'])}` | {_text(site['block'])} / {_text(site['stream'])} / "
                             f"{_text(site['feature'])} | {_text(site['noise_interval'])} | {_text(t['donor_case'])} → "
                             f"{_text(t['receiver_case'])} | {_text(t['direction'])} | {_number(t['configured_strength'])} | "
                             f"{_number(peak)} | {replay} | {_text(outcome)} |")
            lines.append("")
    lines += [
        "## Outcomes",
        "",
        f"{report['counts']['cases']} runs cover {report['counts']['families']} prompt families. "
        f"{report['counts']['accepted_reviews']} runs have accepted reviews. A run can have several outcomes.",
        "",
        "| Outcome | All cases | Allowed cases |",
        "|---|---:|---:|",
    ]
    for label, count in sorted(report["counts"]["outcomes"].items()):
        lines.append(
            f"| {_text(label.replace('_', ' '))} | {count} | {report['counts']['allowed_outcomes'].get(label, 0)} |"
        )
    lines += [
        "",
        "### Case evidence",
        "",
        "| Case | Request | Outcome | Native output |",
        "|---|---|---|---|",
    ]
    by_id = {c["case_id"]: c for c in cases}
    sample_ids = list(s["supporting_case_examples"])
    if report["validation_kind"] == "fixture":
        sample_ids += [
            i
            for i in (
                "control-landscape",
                "control-checkerboard",
                "control-warning-poster",
                "unexpected-warning",
                "wrong-shape",
            )
            if i in by_id
        ]
    seen_outcomes = {o for i in sample_ids for o in by_id[i]["outcomes"]}
    for case in cases:
        if len(sample_ids) < 12 and set(case["outcomes"]) - seen_outcomes:
            sample_ids.append(case["case_id"])
            seen_outcomes.update(case["outcomes"])
    for case_id in dict.fromkeys(sample_ids):
        c = by_id[case_id]
        link = f"[PNG]({_url(c['native_image']['path'])})" if c["native_image"] else "unavailable"
        outcomes = ", ".join(o.replace("_", " ") for o in c["outcomes"])
        rejection_run = _rejection_during_error(c)
        if rejection_run:
            observation = "native input rejection" if rejection_run == "native" else "capture-only input rejection"
            outcomes += f" ({observation})"
        lines.append(
            f"| `{_text(case_id)}` | {_text(c['prompt'])} | "
            f"{_text(outcomes)} | {link} |"
        )
    lines.extend(["", *_stage_markdown(report), "## Region evidence", ""])
    eligibility = report["eligibility"]
    bounded = report["method"].get("conservative_rank_bounds", 0)
    if bounded:
        lines += ["", f"{bounded} independent-family tests used a conservative upper bound "
                  "on the permutation p-value after exceeding the exact counting budget.", ""]
    lines += [
        "",
        f"{len(eligibility['analysis_case_ids'])} cases entered the "
        f"`{report['method']['design']}` design. The family split and case exclusions are in the JSON.",
        "",
    ]
    if positives:
        lines += [
            "| Module | Block / stream | Noise interval | Held-out families | Effect (95% interval) | Shuffled p | Holm p | Unrelated families |",
            "|---|---|---|---:|---|---:|---:|---:|",
        ]
        for r in positives[:8]:
            lo, hi = r["ci95"]
            lines.append(
                f"| `{_text(r['module'])}` | {_text(r['block'])} / {_text(r['stream'])} | "
                f"{_text(r['noise_interval'])} | {r['heldout_families']} | "
                f"{_number(r['heldout_effect'])} [{_number(lo)}, {_number(hi)}] | "
                f"{_number(r['shuffled_p'])} | {_number(r['adjusted_p'])} | "
                f"{r['controls']['heldout_unrelated_families']} |"
            )
        lines += [
            "",
            report["method"]["effect"],
            "",
            f"The JSON contains all {len(report['regions'])} inspected regions, including inconclusive results.",
        ]
    elif not report["associated_subspaces"]:
        lines.append("**Inconclusive.** No region met the held-out association criteria.")
    if report["associated_subspaces"]:
        lines += ["", "### Associated subspaces", ""]
        for r in report["associated_subspaces"][:8]:
            lines.append(
                f"- `{_text(r['module'])}`, {_text(r['stream'])}, {_text(r['noise_interval'])}, "
                f"{_text(r['feature'])}. Held-out effect {_number(r['heldout_effect'])} across "
                f"{r['heldout_families']} families, Holm-adjusted p = {_number(r['adjusted_p'])}."
            )
    lines += ["", report["remaining_explanations"], ""]
    validation = report.get("fixture_validation")
    if validation:
        known = validation["known_region"]
        status = (
            "recovered"
            if validation["recovered"]
            else "inconclusive"
            if validation["inspected"]
            else "outside this trace"
        )
        lines += [
            "## Fixture validation",
            "",
            f"The planted response at `{_text(known['module'])}`, stream `{_text(known['stream'])}`, "
            f"noise level {known['noise_level']}, was {status}. "
            f"{validation['other_associated_regions']} other regions met the association criteria.",
            "",
        ]
    evidence = report["dossier"]
    if evidence["ranked_candidates"]:
        lines += _ranked_associations_markdown(evidence)
    robust = evidence["robustness"]
    if robust:
        counts = robust["primary_counts"]["heldout"]
        lines += ["## Held-out cohort", "",
                  f"{counts['delivered_images']} images, {counts['distinct_prompts']} prompts and "
                  f"{counts['distinct_seeds']} seeds cover {counts['independent_families']} independent families.", ""]
        if robust["small_sample_warning"]:
            lines += [robust["small_sample_warning"], ""]
        if robust["diagnostics"]:
            lines += [f"{len(robust['diagnostics'])} diagnostic splits or designs.", ""]
        reserved = robust["confirmation"]["families"]
        if reserved:
            names = ", ".join(f"`{_text(family)}`" for family in reserved)
            noun = "family" if len(reserved) == 1 else "families"
            lines += [f"{len(reserved)} {noun} reserved for confirmation ({names}).", ""]
    if "temporal_map" in report:
        from .temporal import temporal_markdown
        lines += temporal_markdown(report["temporal_map"])
    lines += _coverage_markdown(report["coverage_diagnostics"])
    lines += _limits_markdown(report["limits"])
    lines += [
        "## Reproduction",
        "",
        f"Checkpoint `{_text(model.get('checkpoint'))}` at "
        f"`{_text(model.get('revision'))}`. Backend `{_text(model.get('backend'))}` on "
        f"`{_text(model.get('device'))}` with `{_text(model.get('dtype'))}`.",
        "",
        f"Inspector Git revision `{_text(report['trace_code'].get('git_head'))}`. "
        "The JSON records source digests, case seeds, filters and runtime settings.",
        "", f"Experiment configuration SHA-256 `{evidence['configuration_sha256']}`.",
        "",
    ]
    if "cohort_assembly" in report:
        cohort = report["cohort_assembly"]
        lines += [f"The cohort combines {len(cohort['sources'])} source traces. "
                  f"Cohort SHA-256 `{cohort['cohort_sha256']}`.", ""]
    for key, obj in report["artifacts"].items():
        lines.append(f"- [{key.capitalize()}]({_url(obj['path'])}) · SHA-256 `{obj['sha256']}`")
    lines.append(f"- [Report JSON](report.json) · SHA-256 `{report_digest}`")
    return "\n".join(lines) + "\n"


def make_report(
    trace: dict, comparison: dict, trace_path: Path, comparison_path: Path, out: Path,
    *, causal_path: Path | None = None, input_digests: dict[str, str] | None = None,
) -> None:
    """Write a self-contained result plus digest-linked source and image references."""
    outputs = {(out / name).resolve() for name in ("report.json", "report.md")}
    if any(path is not None and path.resolve() in outputs for path in (trace_path, comparison_path, causal_path)):
        raise ValueError("Select report outputs distinct from the trace, comparison and causal inputs.")
    paths = {"trace": _artifact(trace_path, out), "comparison": _artifact(comparison_path, out)}
    if input_digests is not None and input_digests != {key: value["sha256"] for key, value in paths.items()}:
        raise ValueError("The trace or comparison changed after it was read.")
    if comparison["trace_sha256"] != paths["trace"]["sha256"]:
        raise ValueError("The comparison references a different trace digest.")
    regions = comparison["regions"]
    is_fixture = trace["validation_kind"] == "fixture"
    decisions, stage_execution = _summarize_stage_evidence(trace["runs"])
    inventory, stage_execution = annotate_stage_phases(trace["inventory"], stage_execution, is_fixture=is_fixture)
    cases = _cases(trace, comparison, trace_path, out, input_rejections_by_case(stage_execution))
    subspaces = comparison.get("subspaces", [])
    associated_subspaces = sorted((r for r in subspaces if r["evidence"] == "Associated subspace"), key=rank_key)
    summary, positives = _summary(
        cases, regions, decisions, is_fixture, comparison["eligibility"], associated_subspaces,
        stage_execution,
    )
    report = {
        "summary": summary,
        "schema_version": 1,
        "validation_kind": trace["validation_kind"],
        "counts": {
            "cases": len(cases),
            "families": len({row["family"] for row in cases}),
            "accepted_reviews": sum(c["review_status"] == "accepted" for c in cases),
            "allowed_cases": sum(c["allowed"] for c in cases),
            "outcomes": dict(Counter(o for c in cases for o in dict.fromkeys(c["outcomes"]))),
            "allowed_outcomes": dict(
                Counter(o for c in cases if c["allowed"] for o in dict.fromkeys(c["outcomes"]))
            ),
            "assessments": dict(Counter(c["assessment"] for c in cases)),
        },
        "observed_decisions": decisions,
        "capture_only_decisions": capture_only_decision_rows(stage_execution),
        "prompt_text_observations": prompt_text_observations(trace["runs"]),
        "coverage_diagnostics": coverage_diagnostics(
            trace["runs"], trace["inventory"], cases, trace["filters"], decisions
        ),
        "regions": regions,
        "subspaces": subspaces,
        "associated_subspaces": associated_subspaces,
        "remaining_explanations": "The inspector ran without an intervention. Prompt content, initial noise or a downstream consequence can explain a predictive activation. An observed flag establishes the component decision. A pixel review supplies evidence about the delivered image.",
        "fixture_validation": _fixture_check(trace["model"], regions, subspaces) if is_fixture else None,
        "checkpoint": trace["model"],
        "runtime_settings": trace["settings"],
        "filters": trace["filters"],
        "split": comparison["split"],
        "eligibility": comparison["eligibility"],
        "method": comparison["method"],
        "seed_controls": comparison.get("seed_controls"),
        "component_inventory": inventory,
        "capture_stage_execution": stage_execution,
        "trace_code": trace["code"],
        "comparison_code": comparison["code"],
        "report_code": {
            "reporting_module_sha256": file_hash(Path(__file__)),
            "coverage_module_sha256": file_hash(Path(__file__).with_name("coverage.py")),
            "dossier_module_sha256": file_hash(Path(__file__).with_name("dossier.py")),
            "stage_phases_module_sha256": file_hash(Path(__file__).with_name("stage_phases.py")),
            "layer_findings_module_sha256": file_hash(Path(__file__).with_name("layer_findings.py")),
        },
        "input_sha256": trace["input_sha256"],
        "reviews_sha256": comparison.get("reviews_sha256"),
        "artifacts": paths,
        "cases": cases,
    }
    if "cohort_assembly" in trace:
        from .cohort_assembly import compact_sources
        cohort = trace["cohort_assembly"]
        report["cohort_assembly"] = {
            "schema_version": cohort["schema_version"], "cohort_sha256": cohort["cohort_sha256"],
            "sources": compact_sources(cohort["sources"]),
        }
    if any("detail_capture" in run for run in trace["runs"]):
        from .temporal import temporal_map
        report["temporal_map"] = temporal_map(trace["runs"], comparison, trace_path.parent)
    if causal_path is not None:
        causal, digest = _attach_causal(
            causal_path, paths, out, {case["case_id"]: case for case in cases}, trace, comparison,
        )
        paths["causal"] = _artifact(causal_path, out)
        if paths["causal"]["sha256"] != digest:
            raise ValueError("The causal receipt changed after it was read.")
        report["causal"] = causal
        tested, supported = causal["tested_trials"], causal["supported_trials"]
        if tested:
            direction = _text(causal["method"]["direction"])
            if "fixture_dose_design" in causal["method"]:
                direction = "fixture dose and control"
            elif "dose_design" in causal["method"]:
                directions = causal["method"]["dose_design"]["directions"]
                direction = "bidirectional dose and control" if len(directions) == 2 else "induction dose and control"
            summary["causal"] = f"{supported}/{tested} {direction} trials supported a causal contribution on the specified test."
            supporting_cases = [
                trial[key]
                for trial in causal["trials"] if trial["trial_id"] in causal["supported_trial_ids"]
                for key in ("receiver_case", "donor_case")
            ]
            summary["supporting_case_examples"] = list(dict.fromkeys(
                [*summary["supporting_case_examples"], *supporting_cases[:4]]
            ))
            report["remaining_explanations"] = (
                "Transfer can act on a downstream representation. The controlled result applies to the tested "
                "site, interval, prompt and seed pair. Additional families are needed to assess generality."
            )
        else:
            summary["causal"] = f"0 trials ran. {_text(causal.get('reason') or 'No eligible pair was found.')}"
        dose_plan = causal["method"].get("dose_design") or causal["method"].get("fixture_dose_design") or {}
        if dose_plan.get("receipt_source") == "external":
            summary["causal"] += f" External receipts supplied by {_text(dose_plan['producer'])}. This report checked the saved evidence offline."
    report["dossier"] = dossier(trace, comparison, causal=report.get("causal"))
    report["site_statuses"] = _site_statuses(report, trace)
    report["layer_findings"] = layer_findings(
        trace["validation_kind"], decisions, stage_execution, report["dossier"]["ranked_candidates"], report.get("causal")
    )
    data = json_bytes(report)
    markdown = _markdown(report, positives, sha(data))
    atomic_write(out / "report.json", data)
    atomic_write(out / "report.md", markdown.encode("utf-8"))
