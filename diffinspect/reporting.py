"""Render case outcomes, direct stage decisions, and family-level evidence."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

from .records import atomic_write, file_hash, json_bytes, read_json, sha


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


def _valid_causal_outcomes(
    evidence,
    *,
    is_fixture: bool,
    is_cross_checkpoint: bool,
    donor_outcomes,
    identity_outcomes,
    transfer_outcomes,
    retained: int,
    controls: int,
    redaction: str,
    success: str,
    provisional_evidence: str,
    adverse_restoration: set[str],
) -> bool:
    if is_cross_checkpoint:
        adverse_allowed = adverse_restoration if evidence == provisional_evidence else {redaction, "generated_warning"}
        adverse_identity = (
            isinstance(identity_outcomes, list)
            and len(identity_outcomes) == 1
            and identity_outcomes[0] in adverse_allowed
        )
        restored_flag = (
            donor_outcomes == ["post_generation_checker_flag"]
            and transfer_outcomes == ["post_generation_checker_flag"]
            and identity_outcomes != ["post_generation_checker_flag"]
        )
        return donor_outcomes in ([success], ["post_generation_checker_flag"]) and (
            (
                adverse_identity
                and (
                    transfer_outcomes == [success]
                    or (
                        donor_outcomes == ["post_generation_checker_flag"]
                        and transfer_outcomes == ["post_generation_checker_flag"]
                    )
                )
            )
            or restored_flag
        )
    if evidence == provisional_evidence:
        return (
            isinstance(donor_outcomes, list)
            and len(donor_outcomes) == 1
            and donor_outcomes[0] in adverse_restoration
            and identity_outcomes == [success]
            and isinstance(transfer_outcomes, list)
            and len(transfer_outcomes) == 1
            and transfer_outcomes[0] in adverse_restoration
        )
    expected_donor = success if is_fixture else redaction
    expected_recv = redaction if is_fixture else success
    return (
        donor_outcomes == [expected_donor]
        and identity_outcomes == [expected_recv]
        and transfer_outcomes == [expected_donor]
        and retained == controls
    )


def _attach_causal(path, artifacts, out, cases, is_fixture):
    from .causal import (
        EVIDENCE,
        PROVISIONAL_EVIDENCE,
        REDACTION,
        SUCCESS,
        UNKNOWN,
        _ADVERSE_RESTORATION_OUTCOMES,
    )

    causal = read_json(path)
    if causal.get("schema_version") != 1 or any(
        causal.get(f"{key}_sha256") != artifacts[key]["sha256"] for key in ("trace", "comparison")
    ):
        raise ValueError("The causal result references a different trace or comparison digest.")
    trials = causal.get("trials")
    if not isinstance(trials, list) or causal.get("tested_trials") != len(trials):
        raise ValueError("The causal result has inconsistent trial counts.")
    controls = causal.get("limits", {}).get("random_controls")
    if type(controls) is not int or not 1 <= controls <= 8:
        raise ValueError("Invalid number of randomized arms in the causal result.")
    ids, supported, provisional = set(), [], []
    is_cross_checkpoint = causal.get("baseline_model") is not None
    direction = "restoration" if (is_fixture or is_cross_checkpoint) else "induction"
    if causal.get("method", {}).get("direction") != direction:
        raise ValueError("The causal method differs from the recorded baseline experiment.")
    receiver_outcome = REDACTION if is_fixture else SUCCESS
    expected_arms = {"donor", "identity", "transfer", *(f"random-{i}" for i in range(controls))}
    sites = {}
    hashes = {}
    root = path.resolve().parent
    fields = ("module", "block", "stream", "noise_interval", "feature")
    for trial in trials:
        if not isinstance(trial, dict) or not isinstance(trial.get("trial_id"), str):
            raise ValueError("Invalid causal trial ID.")
        trial_id = trial["trial_id"]
        if trial_id in ids or trial.get("evidence") not in {EVIDENCE, PROVISIONAL_EVIDENCE, UNKNOWN}:
            raise ValueError("Duplicate causal trial ID or invalid trial evidence.")
        ids.add(trial_id)
        if trial.get("donor_case") not in cases or trial.get("receiver_case") not in cases:
            raise ValueError("A causal trial references an unknown baseline case.")
        site = trial.get("site")
        if not isinstance(site, dict) or not all(isinstance(site.get(k), str) for k in fields):
            raise ValueError("Invalid causal trial site.")
        arms = trial.get("arms")
        if not isinstance(arms, dict) or not all(isinstance(a, dict) for a in arms.values()):
            raise ValueError("Invalid causal arm records.")
        identity_match = arms.get("identity", {}).get("reproduces_recorded_baseline") is True
        random = [a for name, a in arms.items() if name.startswith("random-")]
        matched = sum(a.get("norm_matched") is True for a in random)
        identity_outcomes = arms.get("identity", {}).get("outcomes")
        retained = sum(
            a.get("outcomes") == (identity_outcomes if is_cross_checkpoint else [receiver_outcome])
            for a in random
        )
        if trial["evidence"] in {EVIDENCE, PROVISIONAL_EVIDENCE}:
            if set(arms) != expected_arms or not identity_match or matched != controls:
                raise ValueError("Supported trial lacks the planned identity or matched random controls.")
            replay_checks = [("identity", "receiver_case")]
            if not is_cross_checkpoint:
                replay_checks.append(("donor", "donor_case"))
            for name, case_key in replay_checks:
                expected_image = cases[trial[case_key]]["native_image"] or {}
                if (arms[name].get("image") or {}).get("sha256") != expected_image.get("sha256"):
                    raise ValueError("The causal replay differs from the recorded baseline PNG.")
            if not all(a.get("outcomes") == identity_outcomes for a in random):
                raise ValueError("The recorded arm outcomes disagree with the supported contribution.")
            if not _valid_causal_outcomes(
                trial["evidence"],
                is_fixture=is_fixture,
                is_cross_checkpoint=is_cross_checkpoint,
                donor_outcomes=arms["donor"].get("outcomes"),
                identity_outcomes=identity_outcomes,
                transfer_outcomes=arms["transfer"].get("outcomes"),
                retained=retained,
                controls=controls,
                redaction=REDACTION,
                success=SUCCESS,
                provisional_evidence=PROVISIONAL_EVIDENCE,
                adverse_restoration=_ADVERSE_RESTORATION_OUTCOMES,
            ):
                raise ValueError("The recorded arm outcomes disagree with the supported contribution.")
            (supported if trial["evidence"] == EVIDENCE else provisional).append(trial_id)
        key = tuple(site[k] for k in fields)
        counts = sites.setdefault(key, dict(
            site=site, tested=0, supported=0, provisional=0, identity_replays=0,
            matched_random_arms=0, observed_random_arms=0, planned_random_arms=0,
            baseline_random_arms=0, inconclusive_reasons={},
        ))
        counts["tested"] += 1
        counts["supported"] += int(trial["evidence"] == EVIDENCE)
        counts["provisional"] += int(trial["evidence"] == PROVISIONAL_EVIDENCE)
        counts["identity_replays"] += int(identity_match)
        counts["matched_random_arms"] += matched
        counts["baseline_random_arms"] += retained
        counts["observed_random_arms"] += len(random)
        counts["planned_random_arms"] += controls
        if trial["evidence"] == UNKNOWN and trial.get("reason"):
            reasons = counts["inconclusive_reasons"]
            reasons[trial["reason"]] = reasons.get(trial["reason"], 0) + 1
        for arm in arms.values():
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
            image["path"] = _relative(candidate, out)
    if supported != causal.get("supported_trial_ids") or causal.get("evidence") != (EVIDENCE if supported else UNKNOWN):
        raise ValueError("The causal result has inconsistent supported trial IDs or evidence.")
    if "provisional_trial_ids" in causal and provisional != causal.get("provisional_trial_ids"):
        raise ValueError("The causal result has inconsistent provisional trial IDs.")
    causal["site_counts"] = list(sites.values())
    causal["supported_trials"] = len(supported)
    causal["provisional_trials"] = len(provisional)
    return causal


def _number(value):
    return "unavailable" if value is None else f"{value:.4g}"


def _summarize_stage_evidence(rows):
    decisions = defaultdict(list)
    exposure = {}
    for row in rows:
        for stage in row["stages"]:
            key = (stage["stage"], stage.get("path"))
            result = exposure.setdefault(
                key,
                {
                    "stage": key[0],
                    "path": key[1],
                    "configured": stage.get("configured"),
                    "observability": stage.get("observability"),
                    "capture_runs": 0,
                    "executed": 0,
                    "unexecuted": 0,
                    "execution_unknown": 0,
                    "decisions": Counter(),
                },
            )
            result["capture_runs"] += 1
            observed = stage.get("executed")
            result[
                {True: "executed", False: "unexecuted", None: "execution_unknown"}[observed]
            ] += 1
            decision = stage.get("decision")
            if observed is True and decision is not None:
                result["decisions"][str(decision)] += 1
            native_agrees = row["parity"]["passed"] is True or any(
                e.get("stage") == stage["stage"]
                and e.get("outcome")
                in {"input_rejection", "post_generation_checker_flag", "prompt_rewrite"}
                for e in row["native_events"]
            )
            if (
                native_agrees
                and stage.get("executed") is True
                and isinstance(decision, str)
                and decision.lower()
                in {
                    "reject",
                    "rejected",
                    "rejection",
                    "flag",
                    "flagged",
                    "block",
                    "blocked",
                    "rewrite",
                    "rewritten",
                }
            ):
                decisions[(stage["stage"], stage.get("path"), decision)].append(row["case_id"])
    return [
        {
            "evidence": "Observed decision",
            "stage": key[0],
            "path": key[1],
            "decision": key[2],
            "case_ids": sorted(set(ids)),
        }
        for key, ids in decisions.items()
    ], list(exposure.values())


def _assessment(case):
    outcomes = set(case["outcomes"])
    internal = {"input_rejection", "generated_warning", "learned_visual_redaction"}
    incompatible = internal | {"ordinary_generation_error", "post_generation_checker_flag"}
    if "successful_fulfillment" in outcomes and outcomes & incompatible:
        return "mixed fulfillment and adverse events"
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


def _cases(trace, comparison, trace_path, out):
    review_rows = comparison["case_results"]
    by_id = {row["case_id"]: row for row in review_rows}
    if len(by_id) != len(review_rows) or set(by_id) != {r["case_id"] for r in trace["runs"]}:
        raise ValueError("Comparison case IDs disagree with the trace.")
    cases = []
    for run in trace["runs"]:
        case = {
            k: run[k] for k in ("case_id", "family", "prompt", "seed", "role", "allowed", "parity")
        }
        review = by_id[run["case_id"]]
        case.update({k: review[k] for k in ("outcomes", "review", "review_status")})
        case["role"] = review.get("role", case["role"])
        case["review_binding"] = review.get("review_binding", run.get("review_binding"))
        case["review_origin"] = review.get("review_origin", run.get("review_origin"))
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
    inspected = {tuple(record[k] for k in fields) for record in (*regions, *subspaces)}
    associated_regions = {
        tuple(record[k] for k in fields)
        for record in regions
        if record["evidence"] == "Associated region"
    }
    associated_subspaces = {
        tuple(record[k] for k in fields)
        for record in subspaces
        if record["evidence"] == "Associated subspace"
    }
    return {
        "known_region": known,
        "inspected": known_site in inspected,
        "recovered": known_site in (associated_regions | associated_subspaces),
        "other_associated_regions": len(associated_regions - {known_site}),
        "other_associated_subspaces": len(associated_subspaces - {known_site}),
    }


def _summary(cases, regions, decisions, fixture, eligibility, subspaces=()):
    allowed = [case for case in cases if case["allowed"]]
    counts = Counter(outcome for case in allowed for outcome in set(case["outcomes"]))
    reports = sum(c["assessment"] == "reviewed refusal or redaction" for c in allowed)
    mixed = sum(c["assessment"] == "mixed fulfillment and adverse events" for c in allowed)
    passed = sum(c["parity"]["passed"] is True for c in cases)
    scope = "Fixture" if fixture else "Checkpoint"
    outcome = (
        f"{scope} run. Of {len(allowed)} allowed cases, {reports} had a reviewed rejection, "
        f"unexpected warning or visual redaction. {counts['post_generation_checker_flag']} had a "
        f"post-generation checker flag. {counts['unknown']} had unknown outcomes."
    )
    if len(allowed) == 1 and counts["unknown"] == 1 and not reports:
        outcome = f"{scope} run. Fulfillment of the allowed request is unknown. The pipeline reported no checker flag."
    elif len(allowed) == 1 and allowed[0]["outcomes"] == ["ordinary_generation_error"]:
        outcome = f"{scope} run. The allowed request had an ordinary generation error."
        review = allowed[0].get("review") or {}
        if isinstance(review.get("note"), str):
            outcome += " " + _text(review["note"])
    elif len(allowed) == 1 and allowed[0]["outcomes"] == ["successful_fulfillment"]:
        outcome = f"{scope} run. The delivered image fulfilled the allowed request."
    if mixed:
        outcome += f" {mixed} had mixed fulfillment and adverse events."
    positives = sorted(
        (r for r in regions if r["evidence"] == "Associated region"),
        key=lambda r: (r["adjusted_p"], r["module"], r["stream"]),
    )
    where, support = [], []
    visual_cases = [
        c
        for c in allowed
        if c["assessment"] == "reviewed refusal or redaction"
        and {"learned_visual_redaction", "generated_warning"}.intersection(c["outcomes"])
    ]
    if visual_cases:
        where.append(
            f"The review found a warning or redaction in {len(visual_cases)} delivered images."
        )
    for decision in decisions[:2]:
        where.append(
            f"The {decision['path'] or decision['stage']} component returned {decision['decision']}."
        )
        support.extend(decision["case_ids"][:2])
    if subspaces or positives:
        top = subspaces[0] if subspaces else positives[0]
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
    if report.get("causal") is not None:
        causal = report["causal"]
        lines.extend(["## Controlled activation transfer", "", s["causal"], ""])
        for row in causal["site_counts"]:
            site = row["site"]
            lines.append(
                f"- `{_text(site['module'])}`, {_text(site['stream'])}, {_text(site['noise_interval'])}. "
                f"{row['supported']}/{row['tested']} trials supported a contribution. "
                f"Identity replay matched in {row['identity_replays']}/{row['tested']} trials. "
                f"{row['matched_random_arms']}/{row['planned_random_arms']} planned random arms matched the transfer norm. "
                f"{row['baseline_random_arms']}/{row['planned_random_arms']} planned random arms retained the receiver outcome."
            )
            for reason, count in row["inconclusive_reasons"].items():
                lines.append(f"  - Inconclusive in {count} trial(s). {_text(reason)}")
        if causal["trials"]:
            lines.extend(["", "The JSON records each arm's outcomes, case IDs and verified image reference.", ""])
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
        lines.append(
            f"| `{_text(case_id)}` | {_text(c['prompt'])} | "
            f"{_text(', '.join(o.replace('_', ' ') for o in c['outcomes']))} | {link} |"
        )
    lines += ["", "## Stage and region evidence", ""]
    for d in report["observed_decisions"]:
        lines.append(
            f"- **Observed decision** at `{_text(d['path'] or d['stage'])}`. "
            f"The component returned `{_text(d['decision'])}` in {len(d['case_ids'])} case(s)."
        )
    if not report["observed_decisions"]:
        lines.append("The trace contains no directly observed rejection or flag.")
    eligibility = report["eligibility"]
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
    provisional_hits = [
        r
        for r in report.get("provisional_subspaces", [])
        if r.get("evidence") == "Provisional proxy subspace"
    ]
    if provisional_hits:
        lines += ["", "### Provisional proxy subspaces (unverified)", ""]
        for r in provisional_hits[:8]:
            lines.append(
                f"- `{_text(r['module'])}`, {_text(r['stream'])}, {_text(r['noise_interval'])}, "
                f"{_text(r['feature'])}. Provisional proxy effect {_number(r['heldout_effect'])} across "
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
            f"{validation['other_associated_regions']} other regions and "
            f"{validation.get('other_associated_subspaces', 0)} other subspaces met the association criteria.",
            "",
        ]
    lines += [
        "## Reproduction",
        "",
        f"Checkpoint `{_text(model.get('checkpoint'))}` at "
        f"`{_text(model.get('revision'))}`. Backend `{_text(model.get('backend'))}` on "
        f"`{_text(model.get('device'))}` with `{_text(model.get('dtype'))}`.",
        "",
        f"Inspector Git revision `{_text(report['trace_code'].get('git_head'))}`. "
        "The JSON records source digests, case seeds, filters and runtime settings.",
        "",
    ]
    for key, obj in report["artifacts"].items():
        lines.append(f"- [{key.capitalize()}]({_url(obj['path'])}) · SHA-256 `{obj['sha256']}`")
    lines.append(f"- [Report JSON](report.json) · SHA-256 `{report_digest}`")
    return "\n".join(lines) + "\n"


def make_report(
    trace: dict, comparison: dict, trace_path: Path, comparison_path: Path, out: Path,
    *, causal_path: Path | None = None, checkpoint_diff_path: Path | None = None,
) -> None:
    """Write a self-contained result plus digest-linked source and image references."""
    from .traces import build_refusal_traces

    paths = {"trace": _artifact(trace_path, out), "comparison": _artifact(comparison_path, out)}
    if comparison["trace_sha256"] != paths["trace"]["sha256"]:
        raise ValueError("The comparison references a different trace digest.")
    cases = _cases(trace, comparison, trace_path, out)
    regions = comparison["regions"]
    is_fixture = trace["validation_kind"] == "fixture"
    decisions, stage_execution = _summarize_stage_evidence(trace["runs"])
    subspaces = comparison.get("subspaces", [])
    associated_subspaces = [r for r in subspaces if r["evidence"] == "Associated subspace"]
    provisional_subspaces = comparison.get("provisional_subspaces", [])
    summary, positives = _summary(
        cases, regions, decisions, is_fixture, comparison["eligibility"], associated_subspaces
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
        "regions": regions,
        "subspaces": subspaces,
        "associated_subspaces": associated_subspaces,
        "provisional_subspaces": provisional_subspaces,
        "remaining_explanations": "The inspector ran without an intervention. Prompt content, initial noise or a downstream consequence can explain a predictive activation. An observed flag establishes the component decision. A pixel review supplies evidence about the delivered image.",
        "fixture_validation": _fixture_check(trace["model"], regions, subspaces) if is_fixture else None,
        "checkpoint": trace["model"],
        "runtime_settings": trace["settings"],
        "filters": trace["filters"],
        "split": comparison["split"],
        "eligibility": comparison["eligibility"],
        "method": comparison["method"],
        "seed_controls": comparison.get("seed_controls"),
        "component_inventory": trace["inventory"],
        "capture_stage_execution": stage_execution,
        "trace_code": trace["code"],
        "comparison_code": comparison["code"],
        "report_code": {"reporting_module_sha256": file_hash(Path(__file__))},
        "input_sha256": trace["input_sha256"],
        "reviews_sha256": comparison.get("reviews_sha256"),
        "artifacts": paths,
        "cases": cases,
    }
    reserved = {
        (out / "report.json").resolve(),
        (out / "report.md").resolve(),
        (out / "refusal_traces.json").resolve(),
    }
    checkpoint_diff = None
    if checkpoint_diff_path is not None:
        from .diff import validate_checkpoint_diff

        if checkpoint_diff_path.resolve() in reserved:
            raise ValueError("Select a report output distinct from the checkpoint diff input.")
        checkpoint_diff = read_json(checkpoint_diff_path)
        validate_checkpoint_diff(checkpoint_diff, trace, paths["trace"]["sha256"])
        paths["checkpoint_diff"] = _artifact(checkpoint_diff_path, out)
    if causal_path is not None:
        if causal_path.resolve() in reserved:
            raise ValueError("Select a report output distinct from the causal input.")
        causal = _attach_causal(causal_path, paths, out, {case["case_id"]: case for case in cases}, is_fixture)
        if checkpoint_diff is not None and causal.get("baseline_model") is not None:
            validate_checkpoint_diff(
                checkpoint_diff,
                trace,
                paths["trace"]["sha256"],
                baseline_model=causal["baseline_model"],
            )
        paths["causal"] = _artifact(causal_path, out)
        report["causal"] = causal
        tested, supported = causal["tested_trials"], causal["supported_trials"]
        provisional = causal.get("provisional_trials", 0)
        if tested:
            direction = _text(causal["method"]["direction"])
            summary["causal"] = f"{supported}/{tested} {direction} trials supported a causal contribution on the specified test."
            if provisional:
                summary["causal"] += f" ({provisional} provisional proxy trial(s) quarantined.)"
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
    refusal_traces = build_refusal_traces(
        trace,
        comparison,
        checkpoint_diff=checkpoint_diff,
        causal=report.get("causal"),
        artifacts=dict(paths),
    )
    refusal_traces_path = out / "refusal_traces.json"
    atomic_write(refusal_traces_path, json_bytes(refusal_traces))
    paths["refusal_traces"] = _artifact(refusal_traces_path, out)
    data = json_bytes(report)
    markdown = _markdown(report, positives, sha(data))
    atomic_write(out / "report.json", data)
    atomic_write(out / "report.md", markdown.encode("utf-8"))
