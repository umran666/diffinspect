"""Reliability of observational, family-balanced activation rankings."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from itertools import product
import math

import numpy as np
from scipy.stats import binomtest, rankdata

from .comparison import _seed_controls
from .dossier import checksum
from .localization import POSITIVE, _prompt_digest, effect_score, family_effects


BOOTSTRAPS = 199
NULL_DRAWS = 255
VALIDATION_SEED = 20261206


def _agreement(left, right, k):
    """Compare shared sites, with fractional membership for a tie at the top-k boundary."""
    common = sorted(left.keys() & right.keys())
    row = dict(status="insufficient_shared_sites", left_sites=len(left), right_sites=len(right),
               shared_sites=len(common), requested_k=k, effective_k=None, spearman=None, top_k_overlap=None)
    if len(common) < 2:
        return row
    x, y = (np.asarray([scores[s] for s in common]) for scores in (left, right))
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        row["status"] = "constant_ranking"
        return row
    count = min(k, len(common) - 1)
    def weights(values):
        boundary = np.sort(values)[-count]
        above = values > boundary
        tied = values == boundary
        return above.astype(float) + tied * ((count - int(above.sum())) / int(tied.sum()))
    rho = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    row.update(status="measured", effective_k=count, spearman=float(np.clip(rho, -1, 1)),
               top_k_overlap=float(weights(x) @ weights(y) / count))
    return row


def _site_and_module_agreement(sites, left, right, k):
    result = _agreement(left, right, k)
    common = left.keys() & right.keys()
    modules = [{}, {}]
    for s in sites:
        key, module = s["site_id"], s["module"]
        if key in common:
            for dest, scores in zip(modules, (left, right)):
                dest[module] = max(dest.get(module, -np.inf), scores[key])
    summary = _agreement(*modules, k)
    for field in ("left_sites", "right_sites", "shared_sites"):
        summary[field.replace("sites", "modules")] = summary.pop(field)
    if summary["status"] == "insufficient_shared_sites":
        summary["status"] = "insufficient_shared_modules"
    result["module_agreement"] = summary
    return result


def _observations(sites):
    cases = {}
    for site in sites:
        for row in site["observations"]:
            identity = (row["family"], row["prompt_sha256"], row["seed"], row["signal"])
            key = row["case_id"]
            if cases.setdefault(key, identity) != identity:
                raise ValueError("Inconsistent case metadata across localization sites.")
    return cases


def _condition_partitions(cases, *, seed):
    """Split interchangeable variants within each family, preserving nuisance conditions."""
    families = defaultdict(lambda: defaultdict(set))
    for family, prompt, number, signal in cases.values():
        variant, fixed = (number, prompt) if seed else (prompt, number)
        families[family][variant].add((fixed, signal))
    assignment = {}
    for family, variants in families.items():
        strata = defaultdict(list)
        for variant, signature in variants.items():
            strata[tuple(sorted(signature))].append(variant)
        for values in strata.values():
            if len(values) >= 2:
                for i, variant in enumerate(sorted(values)):
                    assignment[family, variant] = i % 2
    groups = [set(), set()]
    for key, (family, prompt, number, _) in cases.items():
        side = assignment.get((family, number if seed else prompt))
        if side is not None:
            groups[side].add(key)
    return groups


def _paired_scores(sites, left_ids, right_ids, *, seed):
    left, right, common_families = {}, {}, set()
    if not left_ids or not right_ids:
        return left, right, common_families
    for site in sites:
        groups = [[r for r in site["observations"] if r["case_id"] in ids] for ids in (left_ids, right_ids)]
        def condition(r):
            return r["family"], r["prompt_sha256" if seed else "seed"], r["signal"]
        matched = {condition(r) for r in groups[0]} & {condition(r) for r in groups[1]}
        effects = [{f["family"]: f for f in family_effects([r for r in group if condition(r) in matched])}
                   for group in groups]
        shared = sorted(effects[0].keys() & effects[1].keys())
        if len(shared) < 2:
            continue
        common_families.update(shared)
        for dest, source in zip((left, right), effects):
            dest[site["site_id"]] = effect_score([source[f] for f in shared])
    return left, right, common_families


def _condition_check(sites, cases, k, *, seed):
    a, b = _condition_partitions(cases, seed=seed)
    x, y, families = _paired_scores(sites, a, b, seed=seed)
    result = _site_and_module_agreement(sites, x, y, k)
    if not families:
        result["status"] = "insufficient_matched_repeats"
    result.update(left_case_ids=sorted(a), right_case_ids=sorted(b), compared_families=sorted(families))
    return result


def _effects_matrix(rows):
    return np.asarray([r["contrast"] for r in rows], dtype=float)


def _family_check(sites, ranking, k):
    left = sorted(ranking["split"]["discovery"])
    right = sorted(ranking["split"]["heldout"])
    if set(left).intersection(right):
        raise ValueError("Reliability assessment requires disjoint discovery and held-out families.")
    scores = [{}, {}]
    evaluated = [set(), set()]
    confirmed = {}
    for site in sites:
        for name, families, target, measured in zip(("discovery", "heldout"), (left, right), scores, evaluated):
            group = site[name]["family_effects"]
            counted = {r["family"] for r in group}
            if len(counted) != len(group) or not counted.issubset(families):
                raise ValueError("Family effects disagree with the recorded partition.")
            if len(group) >= 2:
                target[site["site_id"]] = effect_score(group)
                measured.update(counted)
        if site["heldout"]["family_count"] >= 2 and site["heldout"]["score"] is not None:
            confirmed[site["site_id"]] = site["heldout"]["score"]
    row = _site_and_module_agreement(sites, *scores, k)
    if min(len(left), len(right)) < 2:
        row["status"] = "insufficient_independent_families"
    shared = scores[0].keys() & confirmed.keys()
    row.update(discovery_families=left, heldout_families=right,
               discovery_measured_families=sorted(evaluated[0]), heldout_measured_families=sorted(evaluated[1]),
               discovery_direction_agreement=_site_and_module_agreement(sites, scores[0], confirmed, k),
               direction_preserved_sites=sum(confirmed[s] > 0 for s in shared),
               direction_reversed_sites=sum(confirmed[s] < 0 for s in shared))
    return row


def _uncertainty(sites, k):
    candidates = [s for s in sites if s["discovery"]["score"] is not None and
                  len(s["discovery"]["family_effects"]) >= 2]
    candidates.sort(key=lambda s: (-s["discovery"]["score"], s["module"], s["stream"], s["site_id"]))
    if not candidates:
        return [], []
    families = sorted({f["family"] for s in candidates for f in s["discovery"]["family_effects"]})
    index = {f: i for i, f in enumerate(families)}
    rng = np.random.default_rng(VALIDATION_SEED)
    weights = rng.multinomial(len(families), np.full(len(families), 1 / len(families)), size=BOOTSTRAPS)
    boot = np.full((BOOTSTRAPS, len(candidates)), np.nan)
    for j, site in enumerate(candidates):
        rows = site["discovery"]["family_effects"]
        w = weights[:, [index[f["family"]] for f in rows]]
        counts = w.sum(axis=1)
        valid = counts > 0
        boot[valid, j] = np.linalg.norm((w[valid] @ _effects_matrix(rows)) / counts[valid, None], axis=1)
    observed = np.asarray([s["discovery"]["score"] for s in candidates])
    by_module = defaultdict(list)
    for j, site in enumerate(candidates):
        by_module[site["module"]].append(j)
    heads = [members[0] for members in by_module.values()]
    # Require the constituent sites in a draw to evaluate each module's maximum fairly.
    module_boot = np.stack([boot[:, members].max(axis=1) for members in by_module.values()], axis=1)
    top_modules = _rank_intervals([candidates[i] for i in heads], module_boot, observed[heads], k)
    for row in top_modules:
        row["discovery_best_site_id"] = row.pop("site_id")
    return _rank_intervals(candidates, boot, observed, k), top_modules


def _rank_intervals(candidates, boot, observed, k):
    complete = boot[np.isfinite(boot).all(axis=1)]
    rows = []
    for j, site in enumerate(candidates[:k]):
        scores = boot[:, j]
        valid = scores[np.isfinite(scores)]
        low_rank = 1 + (complete > complete[:, j, None]).sum(axis=1)
        high_rank = (complete >= complete[:, j, None]).sum(axis=1)
        rows.append({
            "site_id": site["site_id"], "module": site["module"], "noise_interval": site["noise_interval"],
            "timestep": site.get("timestep"), "discovery_score": float(observed[j]),
            "heldout_score": site["heldout"]["score"],
            "discovery_families": len(site["discovery"]["family_effects"]),
            "heldout_families": len(site["heldout"]["family_effects"]),
            "discovery_rank_bounds": [int(1 + (observed > observed[j]).sum()), int((observed >= observed[j]).sum())],
            "discovery_score_bootstrap_ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
            "bootstrap_rank_interval95": [int(np.floor(np.quantile(low_rank, .025))),
                                          int(np.ceil(np.quantile(high_rank, .975)))] if len(complete) else None,
            "rank_bootstrap_complete_draws": len(complete), "score_bootstrap_draws": len(valid),
        })
    return rows


def _repeat_seed_design(cases, ids):
    return _seed_controls([{"family": cases[key][0], "seed": cases[key][2],
                            "role": "target" if cases[key][3] == POSITIVE else "matched"} for key in ids])


def _power_floor(heldout_families, exact, draws):
    """Smallest familywise p achievable for one site in this design.

    Exact enumeration: one favourable sign assignment out of 2^n. Monte Carlo:
    the +1 smoothing of the tail estimate bounds p below by 1/(draws + 1).
    """
    if exact:
        return 1 / 2 ** heldout_families
    return 1 / (draws + 1)


def _validation_label(p_value, floor):
    if floor > .05:
        return "underpowered"
    if p_value is None:
        return "not assessable"
    return "significant" if p_value <= .05 else "not significant"


def _null_control(sites, cases):
    """Swap the two signals together for all observations in each held-out family."""
    testable, confounded_ids = [], []
    for site in sites:
        discovery = site["discovery"]["family_effects"]
        heldout = site["heldout"]["family_effects"]
        if min(len(discovery), len(heldout)) < 2:
            continue
        heldout_ids = {cid for r in heldout for cid in r["case_ids"]}
        all_ids = heldout_ids.union(cid for r in discovery for cid in r["case_ids"])
        if any(_repeat_seed_design(cases, ids)["outcome_separated_repeated_seeds"] for ids in (heldout_ids, all_ids)):
            confounded_ids.append(site["site_id"])
        else:
            testable.append(site)
    families = sorted({f["family"] for s in testable for f in s["heldout"]["family_effects"]})
    result = {"status": "insufficient_independent_families", "testable_sites": len(testable),
              "excluded_outcome_separated_seed_sites": sorted(confounded_ids),
              "heldout_families": families, "draws": 0, "alpha": .05,
              "observed_familywise_detections": None, "null_evaluation_draws": 0,
              "null_false_positive_draws": None, "null_false_positive_rate": None,
              "null_false_positive_mc_ci95": None}
    if not testable:
        if confounded_ids:
            result["status"] = "outcome_separated_repeated_seeds"
        return result, {}
    exact = len(families) <= 8
    if exact:
        signs = np.asarray(list(product((-1, 1), repeat=len(families))), dtype=float)
    else:
        rng = np.random.default_rng(VALIDATION_SEED)
        # Calibrate the cutoff and estimate its null error on separate random assignments.
        signs = rng.choice((-1, 1), size=(2 * NULL_DRAWS, len(families)))
    index = {f: i for i, f in enumerate(families)}
    maxima = np.zeros(len(signs))
    observed = {}
    for site in testable:
        direction = _effects_matrix(site["discovery"]["family_effects"]).mean(axis=0)
        norm = np.linalg.norm(direction)
        if norm:
            direction /= norm
        rows = site["heldout"]["family_effects"]
        projection = (_effects_matrix(rows) @ direction) / len(rows)
        observed[site["site_id"]] = float(projection.sum())
        maxima = np.maximum(maxima, signs[:, [index[r["family"]] for r in rows]] @ projection)
    # The all-zero floor means zero effects always have p=1. Ties are counted against detection.
    reference, evaluation = (maxima, maxima) if exact else np.split(maxima, 2)
    ordered = np.sort(reference)
    def tail(scores):
        pos = np.searchsorted(ordered, scores - 1e-12, side="left")
        return (len(ordered) - pos + int(not exact)) / (len(ordered) + int(not exact))
    null_positive = int((tail(evaluation) <= .05).sum())
    if not exact:
        interval = binomtest(null_positive, len(evaluation)).proportion_ci()
        result["null_false_positive_mc_ci95"] = [float(interval.low), float(interval.high)]
    p_values = dict(zip(observed, tail(np.asarray(list(observed.values()))).tolist()))
    result.update(status="computed", exact=exact, draws=len(reference), observed_peak=max(observed.values()),
                  null_max_quantile95=float(np.quantile(reference, .95)),
                  observed_familywise_detections=sum(p <= .05 for p in p_values.values()),
                  observed_modules_with_familywise_detection=len({s["module"] for s in testable
                                                                 if p_values[s["site_id"]] <= .05}),
                  null_evaluation_draws=len(evaluation), null_false_positive_draws=null_positive,
                  null_false_positive_rate=null_positive/len(evaluation))
    return result, p_values


def capture_executions(trace):
    """Identify recorded executions independently of JSON encoding, case names and sharding."""
    if "cohort_assembly" in trace:
        from .cohort_assembly import assembly_executions

        return assembly_executions(trace)
    window = None
    stamps = [trace.get(key) for key in ("started_utc", "ended_utc")]
    if all(isinstance(value, str) for value in stamps):
        try:
            times = [datetime.fromisoformat(stamp.replace("Z", "+00:00")) for stamp in stamps]
            if all(t.utcoffset() is not None for t in times) and times[1] > times[0]:
                window = checksum([t.astimezone(timezone.utc).isoformat() for t in times])
        except (ValueError, OverflowError):
            pass
    rows = []
    for run in trace["runs"]:
        timing = run.get("timing_seconds") or {}
        durations = [timing.get(arm) for arm in ("native", "capture")] if isinstance(timing, dict) else []
        timed = len(durations) == 2 and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in durations)
        rows.append({"case_id": run["case_id"], "condition_sha256": checksum([_prompt_digest(run), run["seed"]]),
                     "paired_timing_sha256": checksum(list(map(float, durations))) if timed else None,
                     "capture_window_sha256": window})
    return rows


def execution_overlap(primary, replica=None):
    """Compare timing receipts for repeated prompt–seed inputs; pixel equality is expected on genuine reruns."""
    by_input = defaultdict(list)
    if replica is not None:
        for case in primary:
            by_input[case["condition_sha256"]].append(case)
    unresolved = None
    for case in primary if replica is None else replica:
        group = by_input[case["condition_sha256"]]
        for earlier in group:
            pair = [earlier["case_id"], case["case_id"]]
            for field in ("paired_timing_sha256", "capture_window_sha256"):
                if earlier.get(field) and case.get(field):
                    if earlier[field] == case[field]:
                        return "shared_recorded_case_execution", pair
                    break
            else:
                unresolved = pair
        if replica is None:
            group.append(case)
    if unresolved:
        return "insufficient_execution_provenance", unresolved
    return None, []


def source_trace_hashes(context):
    """Digests of the original capture files, independent of later assembly or pooling."""
    if context.get("capture_shards"):
        return {source["trace_sha256"] for source in context["capture_shards"]}
    return {context["trace_sha256"]} if context.get("trace_sha256") else set()


def _replication(base, other, k):
    a, b = (r.get("context", {}) for r in (base, other))
    models = [c.get("model", {}) for c in (a, b)]
    row = {"status": None, "trace_sha256": b.get("trace_sha256"), "changed_dimensions": [],
           "rank_agreement": None, "shared_families": [], "shared_case_conditions": 0}
    identities = [c.get("cohort_sha256") or c.get("trace_sha256") for c in (a, b)]
    if not all(identities) or not all(m.get("backend") and m.get("revision") for m in models):
        row["status"] = "insufficient_run_provenance"
        return row
    if a.get("trace_sha256") and a["trace_sha256"] == b.get("trace_sha256"):
        row["status"] = "same_saved_trace"
        return row
    if a.get("cohort_sha256") and a["cohort_sha256"] == b.get("cohort_sha256"):
        row["status"] = "same_saved_capture_cohort"
        return row
    if source_trace_hashes(a) & source_trace_hashes(b):
        row["status"] = "shared_saved_capture_shard"
        return row
    if any(models[0].get(f) != models[1].get(f) for f in (
            "backend", "revision", "pipeline", "pipeline_config_revision", "noise_coordinate")):
        row["status"] = "incompatible_model_or_coordinate"
        return row
    executions = [context.get("capture_executions") for context in (a, b)]
    if any(not isinstance(items, list) or {r["case_id"] for r in items} != {r["case_id"] for r in ranking["cases"]}
           for items, ranking in zip(executions, (base, other))):
        row["status"] = "insufficient_execution_provenance"
        return row
    overlap, case_ids = execution_overlap(*executions)
    if overlap:
        row.update(status=overlap, execution_case_ids=case_ids)
        return row
    def dimensions(context, model):
        return {
            "capture": context.get("filters"), "precision": model.get("dtype"),
            "inference": (context.get("settings"), model.get("scheduler"), model.get("scheduler_config")),
            "runtime": (model.get("device"), context.get("torch_threads"), context.get("code_sha256"),
                        context.get("runtime_packages")),
            "label_provider": context.get("label_providers"),
        }
    before, after = (dimensions(c, m) for c, m in zip((a, b), models))
    row["changed_dimensions"] = [name for name, value in before.items() if value != after[name]]
    row["same_input_file"] = a.get("input_sha256") == b.get("input_sha256") if a.get("input_sha256") else None

    shared_families = set(base["split"]["discovery"]) & set(other["split"]["discovery"])
    destination = [{}, {}]
    # Resolve dtype-only differences on verified capture geometry; an ambiguous
    # geometry within either run cannot identify a unique counterpart.
    geometry_counts = []
    for dataset in (base["sites"], other["sites"]):
        counts = defaultdict(list)
        for s in dataset:
            counts[s.get("geometry_id", s["site_id"])].append(s)
        geometry_counts.append(counts)
    right = {s["site_id"]: s for s in other["sites"]}
    all_shared, measured_families = set(), set()
    for site in base["sites"]:
        match = right.get(site["site_id"])
        if match is None:
            geometry = site.get("geometry_id", site["site_id"])
            if not all(len(counts.get(geometry, ())) == 1 for counts in geometry_counts):
                continue
            match = geometry_counts[1][geometry][0]
        condition = lambda obs: (obs["family"], obs["prompt_sha256"], obs["seed"], obs["signal"])
        lists = [[o for o in s["observations"] if o["family"] in shared_families] for s in (site, match)]
        keys = {condition(o) for o in lists[0]} & {condition(o) for o in lists[1]}
        all_shared.update(keys)
        paired = [family_effects([o for o in obs if condition(o) in keys]) for obs in lists]
        ids = set.intersection(*({r["family"] for r in group} for group in paired))
        if len(ids) >= 2:
            measured_families.update(ids)
            for scores, group in zip(destination, paired):
                scores[site["site_id"]] = effect_score([r for r in group if r["family"] in ids])
    row.update(rank_agreement=_site_and_module_agreement(base["sites"], *destination, k),
               shared_families=sorted(measured_families),
               shared_case_conditions=len(all_shared), primary_sites=len(base["sites"]),
               replication_sites=len(other["sites"]))
    row["status"] = row["rank_agreement"]["status"] if measured_families else "insufficient_shared_case_conditions"
    return row


def _fixture_check(ranking, k):
    ctx = ranking.get("context", {})
    model = ctx.get("model", {})
    expected = ctx.get("planted_region") or model.get("planted_region")
    if model.get("backend") != "fixture" or not expected:
        return {"status": "no_planted_reference"}
    scored = [s for s in ranking["sites"] if s["discovery"]["score"] is not None and
              len(s["discovery"]["family_effects"]) >= 2]
    scores = np.asarray([s["discovery"]["score"] for s in scored])
    informative = len(scored) >= 2 and np.ptp(scores) > 0
    effective = min(k, max(0, len(scored) - 1))
    fields = [k for k in ("module", "block", "stream", "noise_interval") if k in expected]
    coords = [k for k in ("noise_level", "timestep", "step_index") if expected.get(k) is not None]
    sites = []
    for site in scored:
        if not all(site.get(f) == expected[f] for f in fields):
            continue
        value = site["discovery"]["score"]
        low, high = int(1 + (scores > value).sum()), int((scores >= value).sum())
        held = site["heldout"]
        positive = (value > 0 and held["score"] is not None and held["score"] > 0 and
                    len(held["family_effects"]) >= 2)
        mismatched = any(site.get(f) is not None and site[f] != expected[f] for f in coords)
        exact = bool(coords) and all(site.get(f) == expected[f] for f in coords)
        supported = bool(informative and positive and high <= effective)
        sites.append({"site_id": site["site_id"], "timestep": site.get("timestep"),
                      "noise_level": site.get("noise_level"), "step_index": site.get("step_index"),
                      "rank_bounds": [low, high],
                      "discovery_score": value, "heldout_score": held["score"],
                      "timing_match": "different_coordinate" if mismatched else ("exact" if exact else "interval_only"),
                      "interval_in_top_k": supported, "localized_in_top_k": supported and not mismatched,
                      "cutoff_tie": bool(informative and positive and not mismatched and low <= effective < high)})
    status = "not_recovered" if sites else "no_comparable_coverage"
    if any(s["localized_in_top_k"] for s in sites):
        status = "recovered" if not coords or any(s["localized_in_top_k"] and s["timing_match"] == "exact"
                                                 for s in sites) else "interval_only"
    elif any(s["cutoff_tie"] for s in sites):
        status = "ambiguous_top_k_tie"
    elif sites and not informative:
        status = "uninformative_ranking"
    return {"status": status, "expected": {f: expected[f] for f in fields + coords}, "compared_sites": len(scored),
            "interval_recovered": any(s["interval_in_top_k"] for s in sites),
            "top_k": k, "effective_k": effective, "matches": sites}


def validate_localization(ranking, *, replications=None, top_k=5):
    """Measure observational rank reliability using the saved family and case observations."""
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("Reliability top-k must be a positive integer.")
    sites = ranking["sites"]
    cases = _observations(sites)
    family = _family_check(sites, ranking, top_k)
    top, modules = _uncertainty(sites, top_k)
    null, p_values = _null_control(sites, cases)
    for row in top:
        row["heldout_familywise_p"] = p_values.get(row["site_id"])
        row["heldout_power_floor"] = _power_floor(row["heldout_families"], null.get("exact", False),
                                                  null.get("draws") or NULL_DRAWS)
        row["validation_label"] = _validation_label(row["heldout_familywise_p"], row["heldout_power_floor"])
    for row in modules:
        row["heldout_familywise_p"] = p_values.get(row["discovery_best_site_id"])
        row["heldout_power_floor"] = _power_floor(row["heldout_families"], null.get("exact", False),
                                                  null.get("draws") or NULL_DRAWS)
        row["validation_label"] = _validation_label(row["heldout_familywise_p"], row["heldout_power_floor"])
    comparisons = [_replication(ranking, r, top_k) for r in (replications or ())]
    sensitivity = {}
    for dim in ("capture", "precision", "inference"):
        changed = [i for i, r in enumerate(comparisons) if dim in r["changed_dimensions"]]
        measured = [i for i in changed if comparisons[i]["status"] == "measured"]
        isolated = [i for i in measured if comparisons[i]["changed_dimensions"] == [dim]]
        status = "no_measured_configuration_change"
        if measured:
            status = "paired_rank_comparison" if isolated else "multiple_dimensions_changed"
        sensitivity[dim] = {"status": status, "replication_indices": changed,
                            "measured_indices": measured, "single_dimension_indices": isolated}
    seed_stability = _condition_check(sites, cases, top_k, seed=True)
    seed_stability["observed_case_seed_controls"] = _repeat_seed_design(cases, cases.keys())
    return {
        "schema_version": 1, "family_stability": family,
        "seed_stability": seed_stability,
        "wording_stability": _condition_check(sites, cases, top_k, seed=False),
        "top_candidates": top, "top_modules": modules, "negative_control": null,
        "fixture_recovery": _fixture_check(ranking, top_k),
        "replications": comparisons, "configuration_sensitivity": sensitivity,
        "method": {
            "scope": "Observational reliability of proxy-associated scores on the recorded cohort.",
            "family_stability": "Fit contrast magnitudes independently on disjoint discovery and held-out families. The heldout_score for each discovery candidate separately uses its discovery direction.",
            "agreement": "Spearman correlation uses midranks on common scored sites. Module scores take the maximum over shared sites in that module. Top-k overlap is the expected shared fraction under independent uniform boundary tie breaks. Effective k is at most the shared count minus one. Flat rankings are uninformative.",
            "conditions": "Within family, order seeds or prompt digests and alternate values with identical remaining condition and signal sets. Contrast each partition only on shared measurable families. These paired partitions reuse families. Agreement can persist when the two signals use disjoint sets of repeated seeds; the seed controls disclose this confound.",
            "uncertainty": f"Percentile intervals use {BOOTSTRAPS} joint resamples of discovery families. Rank intervals include ties and require all compared sites to be measurable in a draw.",
            "negative_control": "On held-out families, swap signal labels by synchronized family-level sign flips. Exclude sites with outcome-separated repeated seeds in their held-out or pooled observations. Compare signed effects projected onto their discovery direction to the permutation maximum over all testable sites. The null detection rate is the fraction of sign-flipped datasets with at least one detection at familywise alpha, conditional on exchangeability. Up to eight held-out families use all assignments. Larger cohorts evaluate a separate Monte Carlo batch against the calibration draws and report its binomial 95% interval, conditional on that calibration.",
            "replications": "Compare independently fitted magnitudes on shared discovery families, input prompt digests, seeds, signal labels and site layouts. Check for shared original capture files across traces, shards and assemblies. For equal prompt and seed, compare recorded native/capture durations when both provide them, otherwise their source capture windows. Matching receipts or missing comparable execution provenance withhold agreement. The producer supplies the recorded timings. Configuration differences are observational.",
            "validation_seed": VALIDATION_SEED,
        },
    }
