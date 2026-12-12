"""Reproducible ranking and evidence references shared by both report formats."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict


SITE = ("module", "block", "stream", "noise_interval")


def checksum(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def rank_key(row):
    return (row["adjusted_p"], -row["heldout_effect"], -row["heldout_families"],
            *(str(row.get(k) or "") for k in (*SITE, "feature", "evidence")))


def _causal_configuration(causal):
    """Fingerprint replay conditions separately from measured outcomes and image bytes."""
    method = causal["method"]
    trial_designs = []
    for trial in causal["trials"]:
        design = {k: trial.get(k) for k in ("site", "family", "donor_case", "receiver_case",
                                            "donor_seed", "receiver_seed")}
        design["direction"] = trial.get("direction", method["direction"])
        design["configured_strength"] = trial.get("configured_strength", 1.0)
        trial_designs.append(design)
    return {
        "method": method, "limits": causal["limits"],
        "random_control_seed": causal.get("random_control_seed"),
        "reviews_sha256": causal.get("reviews_sha256"),
        "source_tree_sha256": (causal.get("source") or {}).get("source_tree_sha256"),
        "confirmation_families": causal.get("confirmation_families"),
        "frozen_candidates": causal.get("frozen_candidates"),
        "trial_designs": trial_designs,
    }


def dossier(trace, comparison, *, causal=None):
    runs = trace["runs"]
    qualified = []
    for group in ("regions", "subspaces"):
        for index, row in enumerate(comparison.get(group, ())):
            if row["evidence"] in {"Associated region", "Associated subspace"}:
                qualified.append((row, f"/{group}/{index}"))
    sites = {tuple(row[k] for k in SITE) for row, _ in qualified}
    observed = defaultdict(dict)
    if sites:
        for i, run in enumerate(runs):
            for j, region in enumerate(run.get("regions", ())):
                key = tuple(region[k] for k in SITE)
                if key in sites:
                    observed[key].setdefault(run["case_id"], []).append(f"/runs/{i}/regions/{j}")

    candidates = []
    for rank, (row, pointer) in enumerate(sorted(qualified, key=lambda v: rank_key(v[0])), 1):
        site = tuple(row[k] for k in SITE)
        controls = row.get("controls") or {}
        contributors = sorted(set(
            row.get("development_case_ids", []) + row.get("heldout_case_ids", [])
            + controls.get("development_unrelated_case_ids", []) + controls.get("heldout_unrelated_case_ids", [])
        ))
        candidates.append({
            **{k: row.get(k) for k in (*SITE, "feature", "evidence", "adjusted_p", "heldout_effect",
                                       "ci95", "family_bootstrap_ci95", "heldout_families", "directional_layout")},
            "rank": rank, "comparison_pointer": pointer,
            "contributing_case_ids": contributors,
            "trace_region_pointers": {c: observed[site].get(c, []) for c in contributors},
            "missing_capture_case_ids": row.get("missing_analysis_cases", []),
            "cohort_exclusions_pointer": "/eligibility/excluded_cases",
        })
    model = trace["model"]
    identity = {k: model.get(k) for k in ("backend", "pipeline", "revision", "pipeline_config_revision")}
    # An unpinned legacy checkpoint still needs its recorded identifier.
    if not identity["revision"]:
        identity["checkpoint"] = model.get("checkpoint")
    robustness = comparison.get("robustness") or {}
    config = {
        "checkpoint_sha256": checksum(identity), "settings": trace["settings"],
        "filters": trace["filters"], "input_sha256": trace.get("input_sha256"),
        "trace_source_tree": trace.get("code", {}).get("source_tree_sha256"),
        "comparison_source_tree": comparison.get("code", {}).get("source_tree_sha256"),
        "backend_runtime": {k: model.get(k) for k in ("device", "dtype", "scheduler", "scheduler_config", "adapter")},
        "privacy": trace.get("prompt_storage", "legacy"), "split": comparison.get("split"),
        "robustness": {k: robustness.get(k) for k in ("repeat_split_seeds", "group_folds", "confirmation",
                                                       "family_bootstrap_draws")},
        "diagnostic_designs": [d["name"] for d in robustness.get("diagnostics", ())],
        "reviews_sha256": comparison.get("reviews_sha256"),
        "external_receipts_sha256": comparison.get("external_receipts_sha256"),
    }
    if "cohort_assembly" in trace:
        config["cohort_sha256"] = trace["cohort_assembly"]["cohort_sha256"]
    observation_digest = checksum(config)
    if causal is not None:
        config["causal"] = _causal_configuration(causal)
    return {
        "checkpoint_sha256": config["checkpoint_sha256"],
        "observation_configuration_sha256": observation_digest,
        "configuration_sha256": observation_digest if causal is None else checksum(config),
        "configuration": config, "ranked_candidates": candidates,
        "ranking": "Ascending joint Holm p, then descending held-out effect and independent family count. "
                   "Ties use module, block, stream, interval, feature and evidence label.",
        "external_receipts": [r for c in comparison.get("case_results", ()) for r in c.get("external_receipts") or ()],
        "input_validation": [{"case_id": run["case_id"], "path": s["path"], **receipt}
                             for run in runs for s in run.get("stages", ()) if s["stage"] == "input_validation"
                             for receipt in s.get("validation_history", ())],
        "robustness": robustness,
    }
