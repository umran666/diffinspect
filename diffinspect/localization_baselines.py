"""Compare discovery module rankings on shared activation measurements."""

from collections import defaultdict
from itertools import groupby
import json
from statistics import mean

from .localization import _summaries, family_effects


def _cell(site):
    # Feature and vector width vary across methods for the same physical measurement.
    fields = ("module", "block", "stream", "noise_interval", "time_resolution", "timestep",
              "noise_level", "step_index", "source", "layout")
    return (*[site.get(field) for field in fields], tuple(site.get("timesteps", ())),
            json.dumps(site.get("sampling_layout"), sort_keys=True, separators=(",", ":")))


def _support(site, split):
    used = {case for effect in site[split]["family_effects"] for case in effect["case_ids"]}
    return {row["case_id"]: (tuple(map(tuple, row["region_sources"])), tuple(row.get("sidecar_lines", ())))
            for row in site["observations"] if row["case_id"] in used}


def _magnitude(rows, summary):
    # Freeze the same case cohort as the contrast. Give each family, prompt and seed equal weight.
    used = {case for effect in summary["family_effects"] for case in effect["case_ids"]}
    families = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        if row["case_id"] in used:
            families[row["family"]][row["prompt_sha256"]][row["seed"]].append(row["value"][0])
    family_means = [mean(mean(mean(repeats) for repeats in seeds.values()) for seeds in prompts.values())
                    for prompts in families.values()]
    return mean(family_means) if family_means else None


def _candidate(site, feature, discovery, heldout, *, interval=None, comparable=True):
    return {"module": site["module"], "site_id": site["site_id"], "stream": site["stream"], "feature": feature,
            "discovery_score": discovery, "heldout_score": heldout if comparable else None,
            "heldout_interval_95": interval if comparable else None,
            "discovery_family_count": site["discovery"]["family_count"],
            "heldout_family_count": site["heldout"]["family_count"] if comparable else None}


def _module_order(candidates):
    # Select the site's discovery score before reading its held-out result.
    ordered = sorted(candidates, key=lambda s: (-s["discovery_score"], s["module"], s["stream"], s["site_id"]))
    best = {}
    for site in ordered:
        best.setdefault(site["module"], site)
    modules = []
    for _, group in groupby(best.values(), key=lambda s: s["discovery_score"]):
        tied = list(group)
        low, high = len(modules) + 1, len(modules) + len(tied)
        modules.extend({**s, "rank_bounds": [low, high]} for s in tied)
    return modules


def _reference(modules, expected, top_k):
    if not expected:
        return {"status": "no_known_reference"}
    match = next((s for s in modules if s["module"] == expected), None)
    if match is None:
        return {"status": "reference_unranked_on_common_support"}
    low, high = match["rank_bounds"]
    informative = modules[0]["discovery_score"] != modules[-1]["discovery_score"]

    def membership(k):
        if not informative:
            return "uninformative"
        if k >= len(modules):
            return "all_candidates"
        if low > k:
            return "miss"
        return "hit" if high <= k else "boundary_tie"

    ancestors = [{"module": r["module"], "rank_bounds": r["rank_bounds"],
                  "relation": "higher" if r["discovery_score"] > match["discovery_score"] else "tied"}
                 for r in modules if expected.startswith(r["module"] + ".")
                 and r["discovery_score"] >= match["discovery_score"]]
    return {"status": "ranked" if informative else "uninformative", "rank_bounds": [low, high],
            "top_1": membership(1), "top_k": membership(top_k), "strict_ancestors_at_or_above": ancestors}


def compare_baselines(ranking, *, top_k):
    """Re-score a saved ranking, retaining its discovery split, pairing design and receipt bindings."""
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("Baseline comparison top-k must be a positive integer.")
    sites = [s for s in ranking["sites"] if s["rank"] is not None]
    cells = defaultdict(list)
    for site in sites:
        cells[_cell(site)].append(site)
    candidates = {"full": [], "rms_contrast": [], "rms_magnitude": []}
    support = {"rankable_feature_sites": len(sites), "shared_rankable_feature_sites": 0,
               "shared_measurement_cells": 0, "sites_without_rms": 0, "discovery_receipt_mismatches": 0,
               "heldout_receipt_mismatches": 0}
    for group in cells.values():
        scalar = next((s for s in group if s["feature"] == "mean_rms"), None)
        if scalar is None:
            support["sites_without_rms"] += len(group)
            continue
        support["shared_measurement_cells"] += 1
        discovery_receipts = _support(scalar, "discovery")
        heldout_receipts = _support(scalar, "heldout")
        for site in group:
            if site is not scalar and _support(site, "discovery") != discovery_receipts:
                support["discovery_receipt_mismatches"] += 1
                continue
            comparable = site is scalar or _support(site, "heldout") == heldout_receipts
            if not comparable:
                support["heldout_receipt_mismatches"] += 1
            candidates["full"].append(_candidate(site, site["feature"], site["discovery"]["score"],
                                                 site["heldout"]["score"], interval=site["heldout"]["interval_95"],
                                                 comparable=comparable))
            support["shared_rankable_feature_sites"] += 1
        # The ranker stores [mean, RMS]. Refit an actual one-dimensional RMS contrast.
        rows = [{**row, "value": [row["value"][1]]} for row in scalar["observations"]]
        discovery, heldout = _summaries(family_effects(rows), ranking["split"])
        candidates["rms_contrast"].append(_candidate(scalar, "rms", discovery["score"], heldout["score"],
                                                     interval=heldout["interval_95"]))
        candidates["rms_magnitude"].append(_candidate(scalar, "rms", _magnitude(rows, discovery),
                                                      _magnitude(rows, heldout)))
    context = ranking.get("context", {})
    model = context.get("model", {})
    expected = None
    # The CLI supplies this separate reference from a known fixture implementation.
    if model.get("backend") == "fixture":
        expected = (context.get("planted_region") or {}).get("module")
    methods = {}
    for name, rows in candidates.items():
        modules = _module_order(rows)
        methods[name] = {"modules": modules, "reference": _reference(modules, expected, top_k)}
    support["shared_modules"] = len(methods["full"]["modules"])
    return {"schema_version": 1, "status": "compared" if support["shared_modules"] else "insufficient_common_support",
            "support": support, "top_k": top_k, "reference_module": expected, "methods": methods,
            "method": {"unit": "Each module takes its maximum discovery-site score. Held-out scores use that chosen "
                               "site. Equal scores share rank bounds. Top-k spanning every module is uninformative.",
                       "support": "Rankable cells with mean and RMS, identical physical coordinate and layout, "
                                  "and identical discovery case/source receipts. A held-out receipt mismatch "
                                  "withholds the affected feature's held-out result without changing discovery rank.",
                       "uncertainty": "Rank bounds describe ties. Pointwise 95% intervals for contrast methods "
                                      "use held-out family projections onto the fixed discovery direction. "
                                      "They retain the original ranker's case count and seed-confounding limitations.",
                       "full": "Existing multifeature discovery score on the shared cells.",
                       "rms_contrast": "Absolute discovery-family RMS contrast with the original prompt/seed pairing. "
                                       "Held-out effects are signed using the discovery direction.",
                       "rms_magnitude": "Largest mean RMS on discovery families, equally weighted over families, "
                                        "prompts, seeds and repeats. Scoring ignores label sign on the same "
                                        "label-selected cohort. Held-out score is mean RMS in activation units."},
            "limitations": "Reference ranks describe exact module retrieval on this fixture. A parent may carry the "
                           "same signal. The full method can select multiple features at each measurement. "
                           "Raw RMS depends on tensor scale. A causal attribution or a general comparison of "
                           "methods requires additional experiments."}
