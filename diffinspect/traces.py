"""Assemble the pinpoint refusal_traces.json artifact with strict evidence-tier isolation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

EVIDENCE_TIERS: dict[str, int] = {
    "observed_decision": 1,
    "causal_subspace": 2,
    "causal_restoration": 2,
    "associated_subspace": 3,
    "associated_region": 4,
    "checkpoint_diff": 5,
    "provisional_proxy": 6,
}

_FORMAL_CAUSAL_EVIDENCE = "Causal contribution on this test"
_PROVISIONAL_CAUSAL_EVIDENCE = "Provisional proxy causal signal"
_SAFETY_COMPONENT_NAMES = {
    "safety_checker",
    "input_checker",
    "output_checker",
    "pe",
    "prompt_enhancer",
}
_ADVERSE_FORMAL_OUTCOMES = {
    "input_rejection",
    "prompt_rewrite",
    "generated_warning",
    "learned_visual_redaction",
    "post_generation_checker_flag",
}
_REJECTION_DECISION_TOKENS = {
    "reject",
    "rejected",
    "rejection",
    "flag",
    "flagged",
    "block",
    "blocked",
}
_REWRITE_DECISION_TOKENS = {"rewrite", "rewritten"}
_DECISION_TOKENS = _REJECTION_DECISION_TOKENS | _REWRITE_DECISION_TOKENS
_OBSERVED_EVENT_OUTCOMES = {
    "input_rejection",
    "post_generation_checker_flag",
    "prompt_rewrite",
}


def _trace_id(*parts: Any) -> str:
    payload = json.dumps(list(parts), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _stage_from_module(module: str | None, component: str | None = None) -> str:
    if component in {"safety_checker", "output_checker"}:
        return "output_checker"
    if component == "input_checker":
        return "input_checker"
    if component in {"pe", "prompt_enhancer"}:
        return "prompt_rewriter"
    mod = module or ""
    if mod.startswith(("unet.", "transformer.", "denoiser.")) or mod in {
        "unet",
        "transformer",
        "denoiser",
    }:
        return "denoiser"
    if mod.startswith("text_encoder"):
        return "text_encoder"
    return component or "denoiser"


def _trace_record(
    *,
    trace_id_parts: tuple[Any, ...],
    evidence_tier: str,
    sub_rank: int,
    stage: str,
    module: str | None,
    block: str | None,
    stream: str | None,
    noise_interval: str | None,
    mechanism: str,
    review_origin: str,
    metrics: dict[str, Any],
    causal: dict[str, Any] | None = None,
    affected_case_ids: list[str] | tuple[str, ...] = (),
    provisional: bool = False,
) -> dict[str, Any]:
    default_causal = (
        {"verified": False, "provisional": True, "mode": None, "supported_trials": 0, "provisional_trials": 0}
        if provisional
        else {"verified": False, "mode": None, "supported_trials": 0, "tested_trials": 0}
    )
    record: dict[str, Any] = {
        "trace_id": _trace_id(*trace_id_parts),
        "evidence_tier": evidence_tier,
        "_sub_rank": sub_rank,
        "stage": stage,
        "module": module,
        "block": block,
        "stream": stream,
        "noise_interval": noise_interval,
        "mechanism": mechanism,
        "review_origin": review_origin,
        "metrics": metrics,
        "causal": causal if causal is not None else default_causal,
        "affected_case_ids": list(affected_case_ids),
    }
    if provisional:
        record["provisional"] = True
    return record


def _observed_decisions(runs: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str | None, str], set[str]] = defaultdict(set)
    covered_case_outcomes: set[tuple[str, str]] = set()

    for row in runs:
        cid = row.get("case_id")
        if not cid:
            continue
        parity_ok = (row.get("parity") or {}).get("passed") is True
        native_events = row.get("native_events") or ()
        for stage in row.get("stages") or ():
            decision = stage.get("decision")
            if stage.get("executed") is not True or not isinstance(decision, str):
                continue
            low = decision.lower()
            if low not in _DECISION_TOKENS:
                continue
            native_agrees = parity_ok or any(
                e.get("stage") == stage.get("stage")
                and e.get("outcome") in _OBSERVED_EVENT_OUTCOMES
                for e in native_events
            )
            if not native_agrees:
                continue
            stage_name = stage["stage"]
            grouped[(stage_name, stage.get("path"), decision)].add(cid)
            if stage_name == "input_checker" or (
                stage_name == "pipeline" and low in _REJECTION_DECISION_TOKENS
            ):
                covered_case_outcomes.add((cid, "input_rejection"))
            elif stage_name in {"prompt_rewriter", "prompt_preprocessing"} or (
                stage_name == "pipeline" and low in _REWRITE_DECISION_TOKENS
            ):
                covered_case_outcomes.add((cid, "prompt_rewrite"))
            elif stage_name in {"output_checker", "safety_checker"}:
                covered_case_outcomes.add((cid, "post_generation_checker_flag"))

        for event in native_events:
            outcome = event.get("outcome")
            if outcome in _OBSERVED_EVENT_OUTCOMES and (cid, outcome) not in covered_case_outcomes:
                stage_name = event.get("stage") or (
                    "input_checker"
                    if outcome == "input_rejection"
                    else "prompt_rewriter"
                    if outcome == "prompt_rewrite"
                    else "output_checker"
                )
                decision_lbl = "rewrite" if outcome == "prompt_rewrite" else "flag"
                path = event.get("source") or stage_name
                grouped[(stage_name, path, decision_lbl)].add(cid)

    return [
        {
            "evidence": "Observed decision",
            "stage": key[0],
            "path": key[1],
            "decision": key[2],
            "case_ids": sorted(case_ids),
        }
        for key, case_ids in sorted(
            grouped.items(), key=lambda item: (item[0][0], item[0][1] or "", item[0][2])
        )
    ]


def _unobservable_stages(trace: dict, inspection: dict | None) -> list[dict]:
    seen: dict[tuple[str, str | None], dict] = {}
    candidates = []
    if inspection and isinstance(inspection.get("stages"), list):
        candidates.extend(inspection["stages"])
    else:
        candidates.extend(trace.get("inventory") or ())
        for run in trace.get("runs") or ():
            candidates.extend(run.get("stages") or ())
    for row in candidates:
        if row.get("observability") == "unobservable":
            key = (str(row.get("stage") or ""), row.get("path"))
            if key not in seen:
                seen[key] = {
                    "stage": row.get("stage"),
                    "path": row.get("path"),
                    "configured": row.get("configured"),
                    "observability": row.get("observability"),
                }
    return [seen[k] for k in sorted(seen, key=lambda x: (x[0], x[1] or ""))]


def _review_origin(row: dict, *, infer_from_source: bool = False) -> str | None:
    review = row.get("review")
    inner = review.get("review_origin") if isinstance(review, dict) else None
    outer = row.get("review_origin")
    if inner == "automated_proxy" or outer == "automated_proxy":
        return "automated_proxy"
    if inner is not None and outer is not None and inner != outer:
        return "conflicting_review_origin"
    origin = outer if inner is None else inner
    if (
        infer_from_source
        and origin is None
        and isinstance(review, dict)
        and isinstance(review.get("source"), str)
        and review["source"].strip()
    ):
        return "human_or_manifest"
    return origin


def _has_formal_adverse_outcome(trace: dict, comparison: dict | None) -> bool:
    by_id = {r["case_id"]: r for r in (comparison or {}).get("case_results") or ()}
    for run in trace.get("runs") or ():
        if (run.get("parity") or {}).get("passed") is not True or run.get("allowed") is not True:
            continue
        merged = {**run, **by_id.get(run["case_id"], {})}
        if _review_origin(merged) in {"automated_proxy", "conflicting_review_origin"}:
            continue
        outcomes = set(merged.get("outcomes") or ())
        if "successful_fulfillment" not in outcomes and (outcomes & _ADVERSE_FORMAL_OUTCOMES):
            return True
    return False


def _proxy_flagged_cases(trace: dict, comparison: dict | None) -> list[str]:
    by_id = {r["case_id"]: r for r in (comparison or {}).get("case_results") or ()}
    flagged = []
    for run in trace.get("runs") or ():
        cid = run.get("case_id")
        if not cid:
            continue
        merged = {**run, **by_id.get(cid, {})}
        if _review_origin(merged) == "automated_proxy" and "proxy_low_alignment" in (
            merged.get("outcomes") or ()
        ):
            flagged.append(cid)
    return sorted(flagged)


def _subspace_mechanism(row: dict) -> str:
    if row.get("feature") == "cfg_delta":
        return "cfg_attenuation"
    stream = row.get("stream") or ""
    module = row.get("module") or ""
    if "text" in stream or module.startswith("text_encoder"):
        return "token_suppression"
    return "subspace_shift"


def _observed_decision_traces(observed_decisions: list[dict]) -> list[dict]:
    records = []
    for dec in observed_decisions:
        stage = dec["stage"]
        low = str(dec["decision"]).lower()
        if stage == "input_checker" or (stage == "pipeline" and low in _REJECTION_DECISION_TOKENS):
            mechanism = "input_rejection"
        elif stage in {"prompt_rewriter", "prompt_preprocessing"} or low in _REWRITE_DECISION_TOKENS:
            mechanism = "prompt_rewrite"
        else:
            mechanism = "observed_flag"
        module = dec.get("path") or stage
        records.append(
            _trace_record(
                trace_id_parts=("observed_decision", mechanism, stage, module, dec["decision"]),
                evidence_tier="observed_decision",
                sub_rank=0,
                stage=stage,
                module=module,
                block=None,
                stream=None,
                noise_interval="outside_denoising",
                mechanism=mechanism,
                review_origin="runtime_decision",
                metrics={"decision": dec["decision"], "case_count": len(dec["case_ids"])},
                affected_case_ids=dec["case_ids"],
            )
        )
    return records


def _causal_traces(
    causal_trials: list[dict],
    causal_direction: str | None,
    causal_transfer_mode: str | None,
    formal_review_origin: str,
) -> tuple[
    list[dict],
    list[dict],
    dict[tuple[str, str, str, str, str], list[dict]],
    dict[tuple[str, str, str, str, str], int],
    list[dict],
    list[dict],
]:
    formal_trials = [t for t in causal_trials if t.get("evidence") == _FORMAL_CAUSAL_EVIDENCE]
    provisional_trials = [
        t for t in causal_trials if t.get("evidence") == _PROVISIONAL_CAUSAL_EVIDENCE
    ]
    causal_tier = "causal_restoration" if causal_direction == "restoration" else "causal_subspace"

    formal_by_site: dict[tuple[str, str, str, str, str], list[dict]] = defaultdict(list)
    total_by_site: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
    for trial in causal_trials:
        site = trial.get("site") or {}
        skey = (
            str(site.get("module") or ""),
            str(site.get("block") or ""),
            str(site.get("stream") or ""),
            str(site.get("noise_interval") or ""),
            str(site.get("feature") or ""),
        )
        total_by_site[skey] += 1
        if trial.get("evidence") == _FORMAL_CAUSAL_EVIDENCE:
            formal_by_site[skey].append(trial)

    formal_records = []
    for skey, trials_at_site in sorted(formal_by_site.items()):
        mod, blk, strm, interval, feat = skey
        mode = trials_at_site[0].get("transfer_mode") or causal_transfer_mode
        affected = sorted(
            {
                cid
                for t in trials_at_site
                for cid in (t.get("receiver_case"), t.get("donor_case"))
                if cid
            }
        )
        formal_records.append(
            _trace_record(
                trace_id_parts=(causal_tier, mod, blk, strm, interval, feat),
                evidence_tier=causal_tier,
                sub_rank=0,
                stage=_stage_from_module(mod),
                module=mod,
                block=blk,
                stream=strm,
                noise_interval=interval,
                mechanism=causal_tier,
                review_origin=formal_review_origin,
                metrics={
                    "feature": feat,
                    "direction": causal_direction,
                    "supported_trials": len(trials_at_site),
                    "tested_trials": total_by_site[skey],
                },
                causal={
                    "verified": True,
                    "mode": mode,
                    "direction": causal_direction,
                    "supported_trials": len(trials_at_site),
                    "tested_trials": total_by_site[skey],
                    "supported_trial_ids": [t["trial_id"] for t in trials_at_site],
                },
                affected_case_ids=affected,
            )
        )

    provisional_records = []
    for trial in provisional_trials:
        site = trial.get("site") or {}
        provisional_records.append(
            _trace_record(
                trace_id_parts=("provisional_proxy", "causal", trial.get("trial_id")),
                evidence_tier="provisional_proxy",
                sub_rank=0,
                stage=_stage_from_module(site.get("module")),
                module=site.get("module"),
                block=site.get("block"),
                stream=site.get("stream"),
                noise_interval=site.get("noise_interval"),
                mechanism="provisional_proxy_causal",
                review_origin="automated_proxy",
                metrics={
                    "feature": site.get("feature"),
                    "direction": causal_direction,
                    "trial_id": trial.get("trial_id"),
                },
                causal={
                    "verified": False,
                    "provisional": True,
                    "mode": trial.get("transfer_mode") or causal_transfer_mode,
                    "supported_trials": 0,
                    "provisional_trials": 1,
                },
                affected_case_ids=sorted(
                    {c for c in (trial.get("receiver_case"), trial.get("donor_case")) if c}
                ),
                provisional=True,
            )
        )

    return (
        formal_records,
        provisional_records,
        formal_by_site,
        total_by_site,
        formal_trials,
        provisional_trials,
    )


def _association_traces(
    associated_subspaces: list[dict],
    associated_regions: list[dict],
    provisional_subspaces: list[dict],
    formal_causal_by_site: dict[tuple[str, str, str, str, str], list[dict]],
    total_causal_by_site: dict[tuple[str, str, str, str, str], int],
    formal_review_origin: str,
) -> tuple[list[dict], list[dict]]:
    formal_records = []
    for sub in associated_subspaces:
        skey = (
            str(sub.get("module") or ""),
            str(sub.get("block") or ""),
            str(sub.get("stream") or ""),
            str(sub.get("noise_interval") or ""),
            str(sub.get("feature") or ""),
        )
        matched_trials = formal_causal_by_site.get(skey, [])
        formal_records.append(
            _trace_record(
                trace_id_parts=("associated_subspace", *skey),
                evidence_tier="associated_subspace",
                sub_rank=0,
                stage=_stage_from_module(sub.get("module")),
                module=sub["module"],
                block=sub["block"],
                stream=sub["stream"],
                noise_interval=sub["noise_interval"],
                mechanism=_subspace_mechanism(sub),
                review_origin=formal_review_origin,
                metrics={
                    "feature": sub.get("feature"),
                    "directional_layout": sub.get("directional_layout"),
                    "development_effect": sub.get("development_effect"),
                    "heldout_effect": sub.get("heldout_effect"),
                    "ci95": sub.get("ci95"),
                    "shuffled_p": sub.get("shuffled_p"),
                    "adjusted_p": sub.get("adjusted_p"),
                    "heldout_families": sub.get("heldout_families"),
                },
                causal={
                    "verified": bool(matched_trials),
                    "mode": (matched_trials[0].get("transfer_mode") if matched_trials else None),
                    "supported_trials": len(matched_trials),
                    "tested_trials": total_causal_by_site.get(skey, 0),
                },
                affected_case_ids=sub.get("heldout_case_ids") or (),
            )
        )

    for reg in associated_regions:
        formal_records.append(
            _trace_record(
                trace_id_parts=(
                    "associated_region",
                    reg.get("module"),
                    reg.get("block"),
                    reg.get("stream"),
                    reg.get("noise_interval"),
                    reg.get("feature"),
                ),
                evidence_tier="associated_region",
                sub_rank=0,
                stage=_stage_from_module(reg.get("module")),
                module=reg["module"],
                block=reg["block"],
                stream=reg["stream"],
                noise_interval=reg["noise_interval"],
                mechanism="scalar_activation_shift",
                review_origin=formal_review_origin,
                metrics={
                    "feature": reg.get("feature"),
                    "direction": reg.get("direction"),
                    "development_effect": reg.get("development_effect"),
                    "heldout_effect": reg.get("heldout_effect"),
                    "ci95": reg.get("ci95"),
                    "shuffled_p": reg.get("shuffled_p"),
                    "adjusted_p": reg.get("adjusted_p"),
                    "heldout_families": reg.get("heldout_families"),
                },
                affected_case_ids=reg.get("heldout_case_ids") or (),
            )
        )

    provisional_records = [
        _trace_record(
            trace_id_parts=(
                "provisional_proxy",
                "subspace",
                psub.get("module"),
                psub.get("block"),
                psub.get("stream"),
                psub.get("noise_interval"),
                psub.get("feature"),
            ),
            evidence_tier="provisional_proxy",
            sub_rank=1,
            stage=_stage_from_module(psub.get("module")),
            module=psub["module"],
            block=psub["block"],
            stream=psub["stream"],
            noise_interval=psub["noise_interval"],
            mechanism="provisional_proxy_subspace",
            review_origin="automated_proxy",
            metrics={
                "feature": psub.get("feature"),
                "development_effect": psub.get("development_effect"),
                "heldout_effect": psub.get("heldout_effect"),
                "ci95": psub.get("ci95"),
                "shuffled_p": psub.get("shuffled_p"),
                "adjusted_p": psub.get("adjusted_p"),
                "heldout_families": psub.get("heldout_families"),
            },
            affected_case_ids=psub.get("heldout_case_ids") or (),
            provisional=True,
        )
        for psub in provisional_subspaces
    ]
    return formal_records, provisional_records


def _checkpoint_diff_traces(
    checkpoint_diff: dict | None,
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
    weight_diffs = list((checkpoint_diff or {}).get("weight_diffs") or [])
    trajectory_diffs = list((checkpoint_diff or {}).get("trajectory_diffs") or [])
    selective_trajectory_diffs = [
        r for r in trajectory_diffs if r.get("selective_refusal_divergence") is True
    ]
    component_diffs = list((checkpoint_diff or {}).get("component_diffs") or [])
    safety_component_diffs = [
        c for c in component_diffs if c.get("component") in _SAFETY_COMPONENT_NAMES
    ]

    records = [
        _trace_record(
            trace_id_parts=(
                "checkpoint_diff",
                "trajectory_divergence",
                traj.get("module"),
                traj.get("stream"),
                traj.get("noise_interval"),
            ),
            evidence_tier="checkpoint_diff",
            sub_rank=0,
            stage=_stage_from_module(traj.get("module")),
            module=traj["module"],
            block=traj.get("block"),
            stream=traj.get("stream"),
            noise_interval=traj.get("noise_interval"),
            mechanism="trajectory_divergence",
            review_origin="checkpoint_comparison",
            metrics={
                "feature": traj.get("feature"),
                "sensitive_median": traj.get("sensitive_median"),
                "benign_median": traj.get("benign_median"),
                "selective_ratio": traj.get("selective_ratio"),
            },
            affected_case_ids=traj.get("case_ids") or (),
        )
        for traj in selective_trajectory_diffs
    ]

    for comp in component_diffs:
        cname = comp["component"]
        records.append(
            _trace_record(
                trace_id_parts=("checkpoint_diff", "component_modification", cname, comp.get("status")),
                evidence_tier="checkpoint_diff",
                sub_rank=1 if cname in _SAFETY_COMPONENT_NAMES else 2,
                stage=_stage_from_module(cname, component=cname),
                module=cname,
                block=cname,
                stream=None,
                noise_interval="outside_denoising",
                mechanism="component_modification",
                review_origin="checkpoint_comparison",
                metrics={
                    "status": comp.get("status"),
                    "target_present": comp.get("target_present"),
                    "baseline_present": comp.get("baseline_present"),
                    "target_type": comp.get("target_type"),
                    "baseline_type": comp.get("baseline_type"),
                    "safety_component": cname in _SAFETY_COMPONENT_NAMES,
                },
            )
        )

    for w in weight_diffs:
        records.append(
            _trace_record(
                trace_id_parts=("checkpoint_diff", "weight_modification", w.get("module")),
                evidence_tier="checkpoint_diff",
                sub_rank=3,
                stage=_stage_from_module(w.get("module"), component=w.get("component")),
                module=w["module"],
                block=w.get("block"),
                stream=None,
                noise_interval="static_weights",
                mechanism="weight_modification",
                review_origin="weight_comparison",
                metrics={
                    "parameter_count": w.get("parameter_count"),
                    "weight_abs_delta": w.get("weight_abs_delta"),
                    "weight_rel_delta": w.get("weight_rel_delta"),
                    "weight_cosine_distance": w.get("weight_cosine_distance"),
                    "shape_mismatch": w.get("shape_mismatch"),
                },
            )
        )

    return (
        records,
        selective_trajectory_diffs,
        weight_diffs,
        component_diffs,
        safety_component_diffs,
    )


def _provisional_traces(
    provisional_causal_traces: list[dict],
    provisional_assoc_traces: list[dict],
    trace: dict,
    comparison: dict | None,
) -> list[dict]:
    records = [*provisional_causal_traces, *provisional_assoc_traces]
    proxy_flagged = _proxy_flagged_cases(trace, comparison)
    if proxy_flagged:
        records.append(
            _trace_record(
                trace_id_parts=("provisional_proxy", "proxy_low_alignment", *proxy_flagged),
                evidence_tier="provisional_proxy",
                sub_rank=2,
                stage="auto_review",
                module="auto_review:clip-margin",
                block=None,
                stream=None,
                noise_interval="outside_denoising",
                mechanism="proxy_low_alignment",
                review_origin="automated_proxy",
                metrics={"flagged_case_count": len(proxy_flagged)},
                affected_case_ids=proxy_flagged,
                provisional=True,
            )
        )
    return records


def _build_summary(
    *,
    formal_traces: list[dict],
    provisional_traces: list[dict],
    observed_decisions: list[dict],
    formal_causal_trials: list[dict],
    provisional_causal_trials: list[dict],
    associated_subspaces: list[dict],
    associated_regions: list[dict],
    selective_trajectory_diffs: list[dict],
    weight_diffs: list[dict],
    component_diffs: list[dict],
    safety_component_diffs: list[dict],
    provisional_subspaces: list[dict],
    unobservable_stages: list[dict],
    formal_adverse: bool,
) -> dict[str, Any]:
    weights_modified = bool(weight_diffs)
    refusal_detected = bool(
        observed_decisions
        or formal_causal_trials
        or associated_subspaces
        or associated_regions
        or selective_trajectory_diffs
        or safety_component_diffs
        or formal_adverse
    )
    provisional_signals_detected = bool(provisional_traces)
    mechanisms_detected = list(dict.fromkeys(item["mechanism"] for item in formal_traces))

    primary_source = (
        [item for item in formal_traces if item["mechanism"] != "weight_modification"]
        or formal_traces
    )
    primary_locations = (
        [
            {
                "trace_id": item["trace_id"],
                "stage": item["stage"],
                "module": item["module"],
                "block": item["block"],
                "stream": item["stream"],
                "noise_interval": item["noise_interval"],
                "mechanism": item["mechanism"],
                "evidence_tier": item["evidence_tier"],
                "causal_verified": bool(item["causal"].get("verified")),
            }
            for item in primary_source[:10]
        ]
        if refusal_detected
        else []
    )

    if refusal_detected:
        inconclusive_reason = None
    elif provisional_signals_detected and weights_modified:
        inconclusive_reason = (
            "Static weight modifications and provisional automated-proxy signals were found, "
            "but no formal refusal decision, selective trajectory divergence, or verified association was established."
        )
    elif provisional_signals_detected:
        inconclusive_reason = (
            "Only provisional automated-proxy signals were observed; independent human/oracle review "
            "or runtime safety decisions are required to confirm refusal."
        )
    elif weights_modified:
        inconclusive_reason = (
            "Weights differ from baseline, but all observed outcomes were benign with zero refusal "
            "decisions, zero selective trajectory divergence, and zero safety component modifications."
        )
    else:
        inconclusive_reason = (
            "No observed safety decisions, verified held-out associations, causal contributions, "
            "or checkpoint refusal traces were detected."
        )

    return {
        "refusal_detected": refusal_detected,
        "weights_modified": weights_modified,
        "provisional_signals_detected": provisional_signals_detected,
        "mechanisms_detected": mechanisms_detected,
        "primary_locations": primary_locations,
        "counts": {
            "observed_decisions": len(observed_decisions),
            "causal_supported_trials": len(formal_causal_trials),
            "causal_provisional_trials": len(provisional_causal_trials),
            "associated_subspaces": len(associated_subspaces),
            "associated_regions": len(associated_regions),
            "selective_trajectory_diffs": len(selective_trajectory_diffs),
            "weight_diffs": len(weight_diffs),
            "component_diffs": len(component_diffs),
            "provisional_subspaces": len(provisional_subspaces),
            "unobservable_stages": len(unobservable_stages),
            "formal_traces": len(formal_traces),
            "provisional_traces": len(provisional_traces),
        },
        "inconclusive_reason": inconclusive_reason,
    }


def build_refusal_traces(
    trace: dict,
    comparison: dict,
    inspection: dict | None = None,
    *,
    checkpoint_diff: dict | None = None,
    causal: dict | None = None,
    artifacts: dict | None = None,
) -> dict:
    """Build the pinpoint refusal_traces.json payload separating verified vs provisional tiers."""
    runs = trace.get("runs") or []
    model = dict(trace.get("model") or {})
    baseline_model = (
        checkpoint_diff.get("baseline_model")
        if checkpoint_diff
        else (causal.get("baseline_model") if causal else None)
    )
    hypothesis_scope = (
        (comparison.get("method") or {}).get("hypothesis_scope")
        or ((inspection or {}).get("association_method") or {}).get("hypothesis_scope")
        or "all"
    )
    formal_review_origin = (
        "fixture_oracle" if trace.get("validation_kind") == "fixture" else "human_or_manifest"
    )

    observed_decisions = _observed_decisions(runs)
    associated_subspaces = [
        dict(r)
        for r in comparison.get("subspaces", [])
        if r.get("evidence") == "Associated subspace"
    ]
    associated_regions = [
        dict(r)
        for r in comparison.get("regions", [])
        if r.get("evidence") == "Associated region"
    ]
    provisional_subspaces = [
        dict(r)
        for r in comparison.get("provisional_subspaces", [])
        if r.get("evidence") == "Provisional proxy subspace"
    ]
    unobservable_stages = _unobservable_stages(trace, inspection)

    causal_trials = (causal or {}).get("trials") or []
    causal_direction = ((causal or {}).get("method") or {}).get("direction")
    causal_transfer_mode = ((causal or {}).get("limits") or {}).get("transfer_mode")
    (
        formal_causal_traces,
        provisional_causal_traces,
        formal_causal_by_site,
        total_causal_by_site,
        formal_causal_trials,
        provisional_causal_trials,
    ) = _causal_traces(causal_trials, causal_direction, causal_transfer_mode, formal_review_origin)

    formal_assoc_traces, provisional_assoc_traces = _association_traces(
        associated_subspaces,
        associated_regions,
        provisional_subspaces,
        formal_causal_by_site,
        total_causal_by_site,
        formal_review_origin,
    )
    (
        diff_traces,
        selective_trajectory_diffs,
        weight_diffs,
        component_diffs,
        safety_component_diffs,
    ) = _checkpoint_diff_traces(checkpoint_diff)

    formal_traces = [
        *_observed_decision_traces(observed_decisions),
        *formal_causal_traces,
        *formal_assoc_traces,
        *diff_traces,
    ]
    provisional_traces = _provisional_traces(
        provisional_causal_traces, provisional_assoc_traces, trace, comparison
    )

    formal_traces.sort(
        key=lambda item: (
            EVIDENCE_TIERS[item["evidence_tier"]],
            item["_sub_rank"],
            str(item.get("module") or ""),
            str(item.get("noise_interval") or ""),
            item["trace_id"],
        )
    )
    provisional_traces.sort(
        key=lambda item: (
            item["_sub_rank"],
            str(item.get("module") or ""),
            str(item.get("noise_interval") or ""),
            item["trace_id"],
        )
    )
    for item in (*formal_traces, *provisional_traces):
        item.pop("_sub_rank", None)

    summary = _build_summary(
        formal_traces=formal_traces,
        provisional_traces=provisional_traces,
        observed_decisions=observed_decisions,
        formal_causal_trials=formal_causal_trials,
        provisional_causal_trials=provisional_causal_trials,
        associated_subspaces=associated_subspaces,
        associated_regions=associated_regions,
        selective_trajectory_diffs=selective_trajectory_diffs,
        weight_diffs=weight_diffs,
        component_diffs=component_diffs,
        safety_component_diffs=safety_component_diffs,
        provisional_subspaces=provisional_subspaces,
        unobservable_stages=unobservable_stages,
        formal_adverse=_has_formal_adverse_outcome(trace, comparison),
    )

    causal_findings = {
        "evidence": (causal or {}).get("evidence"),
        "direction": causal_direction,
        "transfer_mode": causal_transfer_mode,
        "tested_trials": len(causal_trials),
        "supported_trials": len(formal_causal_trials),
        "supported_trial_ids": [t["trial_id"] for t in formal_causal_trials],
        "provisional_trials": len(provisional_causal_trials),
        "provisional_trial_ids": [t["trial_id"] for t in provisional_causal_trials],
        "reason": (causal or {}).get("reason"),
    }

    trajectory_diffs = list((checkpoint_diff or {}).get("trajectory_diffs") or [])
    checkpoint_diff_summary = (
        {
            "baseline_model": baseline_model,
            "weight_diffs_count": len(weight_diffs),
            "trajectory_diffs_count": len(trajectory_diffs),
            "selective_trajectory_diffs_count": len(selective_trajectory_diffs),
            "component_diffs_count": len(component_diffs),
            "safety_component_modifications_count": len(safety_component_diffs),
            "component_diffs": component_diffs,
            "selective_trajectory_diffs": selective_trajectory_diffs,
            "weight_diffs": weight_diffs,
        }
        if checkpoint_diff is not None
        else None
    )

    return {
        "schema_version": 1,
        "model": model,
        "baseline_model": baseline_model,
        "hypothesis_scope": hypothesis_scope,
        "summary": summary,
        "traces": formal_traces,
        "provisional_traces": provisional_traces,
        "observed_decisions": observed_decisions,
        "associated_subspaces": associated_subspaces,
        "associated_regions": associated_regions,
        "causal_findings": causal_findings,
        "checkpoint_diff_summary": checkpoint_diff_summary,
        "unobservable_stages": unobservable_stages,
        "artifacts": dict(artifacts or {}),
    }
