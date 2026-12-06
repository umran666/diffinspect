"""Descriptive layer rankings from matched proxy-labeled captures."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.stats import t as student_t

from .comparison import _seed_controls, _split


POSITIVE = "refusal_associated"
ORDINARY = "ordinary"


def _hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _prompt_digest(row):
    if row.get("prompt_sha256"):
        return row["prompt_sha256"]
    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Each case requires a prompt or its recorded digest.")
    return prompt[7:] if prompt.startswith("sha256:") else _hash(prompt)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(values):
    return isinstance(values, (list, tuple)) and len(values) > 0 and all(_number(x) for x in values)


def _time_cell(region):
    step = region.get("timestep")
    steps = region.get("timesteps")
    noise = region.get("noise_level")
    level = float(noise) if _number(noise) else None
    if _number(step):
        return "timestep", float(step), (float(step),), level
    steps = tuple(sorted({float(x) for x in steps if _number(x)})) if isinstance(steps, (list, tuple)) else ()
    if len(steps) == 1:
        return "timestep", steps[0], steps, level
    if steps:
        return "noise_interval", None, steps, None
    if level is not None:
        return "noise_level", None, (), level
    return "noise_interval", None, (), None


def _features(region):
    if "calls" in region and (type(region["calls"]) is not int or region["calls"] < 1):
        return
    layout = region.get("directional_layout")
    if not isinstance(layout, str):
        layout = None
    for name in ("directional", "cfg_delta"):
        if isinstance(layout, str) and _vector(region.get(name)):
            yield name, layout, region[name]
    scalars = [region.get("mean"), region.get("rms")]
    if _vector(scalars) and region.get("directional_status") != "incompatible layouts across calls":
        shape = region.get("shape")
        shape = tuple(shape) if isinstance(shape, (list, tuple)) else ()
        yield "mean_rms", layout or ("shape:" + str(shape) if shape else "legacy_scalar"), scalars


def _contrast(a, b):
    """L2-normalized paired difference with a defined zero for two zero vectors."""
    # Scale before taking norms or subtracting so finite, very large values stay finite.
    scale = max(np.max(np.abs(a)), np.max(np.abs(b)))
    if scale == 0:
        return np.zeros_like(a)
    a, b = a / scale, b / scale
    return (a - b) / (np.linalg.norm(a) + np.linalg.norm(b))


def _mean(vectors, weights=None):
    if len(vectors) == 1:
        return np.asarray(vectors[0], dtype=np.float64)
    values = np.asarray(vectors, dtype=np.float64)
    # Scaling each feature keeps even repeated near-maximum finite activations representable.
    scale = np.max(np.abs(values), axis=0)
    scale[scale == 0] = 1
    return np.clip(np.average(values / scale, axis=0, weights=weights), -1, 1) * scale


def family_effects(observations):
    """Build one equal-weight contrast per family, first averaging repeats of a seed."""
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    same_prompt_families = set()
    for row in observations:
        if row["signal"] in (POSITIVE, ORDINARY):
            cells[row["family"]][row["signal"]][row["prompt_sha256"]][row["seed"]].append(row)
            if row.get("pairing_design") == "same_prompt":
                same_prompt_families.add(row["family"])
    effects = []
    for family, groups in sorted(cells.items()):
        if not groups.get(POSITIVE) or not groups.get(ORDINARY):
            continue
        shared = sorted(groups[POSITIVE].keys() & groups[ORDINARY].keys())
        if not shared and family in same_prompt_families:
            continue
        used, means = [], {}
        for signal in (POSITIVE, ORDINARY):
            means[signal] = {}
            for prompt in shared or sorted(groups[signal]):
                seeds = groups[signal][prompt]
                by_seed = []
                for _, repeats in sorted(seeds.items()):
                    used.extend(r["case_id"] for r in repeats)
                    by_seed.append(_mean([r["value"] for r in repeats]))
                means[signal][prompt] = _mean(by_seed)
        if shared:
            contrast = np.mean([_contrast(means[POSITIVE][p], means[ORDINARY][p]) for p in shared], axis=0)
        else:
            contrast = _contrast(_mean(list(means[POSITIVE].values())), _mean(list(means[ORDINARY].values())))
        effects.append({"family": family, "design": "same_prompt" if shared else "within_family",
                        "contrast": contrast.tolist(), "case_ids": sorted(used)})
    return effects


def effect_score(effects):
    """Discovery-style magnitude of an equal-family mean contrast."""
    if not effects:
        return None
    return float(min(1.0, np.linalg.norm(np.mean([r["contrast"] for r in effects], axis=0))))


@lru_cache(maxsize=128)
def _t_critical(families):
    return float(student_t.ppf(.975, families - 1))


def _summaries(effects, split):
    heldout = set(split["heldout"])
    discovery = [row for row in effects if row["family"] not in heldout]
    validation = [row for row in effects if row["family"] in heldout]
    direction = None
    if discovery:
        center = np.mean([r["contrast"] for r in discovery], axis=0)
        length = np.linalg.norm(center)
        if length:
            direction = center / length
    summaries = []
    for fitting, rows in ((True, discovery), (False, validation)):
        score, interval = None, None
        if fitting:
            score = effect_score(rows)
        if rows and direction is not None:
            projected = np.array([r["contrast"] for r in rows]) @ direction
            if not fitting:
                score = float(np.clip(projected.mean(), -1, 1))
            if len(rows) >= 2:
                margin = float(_t_critical(len(rows)) * projected.std(ddof=1) / math.sqrt(len(rows)))
                interval = [max(-1.0, score - margin), min(1.0, score + margin)]
        summaries.append({"score": score, "interval_95": interval, "family_count": len(rows), "family_effects": rows})
    return summaries


def _case_rows(trace, labels):
    supplied = {}
    for row in labels["cases"]:
        if row["case_id"] in supplied:
            raise ValueError("Repeated label case ID.")
        supplied[row["case_id"]] = row["signal"]
    cases, excluded, input_groups, families = {}, {}, defaultdict(list), {}
    for run in sorted(trace["runs"], key=lambda r: r["case_id"]):
        case = run["case_id"]
        if case in cases:
            raise ValueError("Repeated capture case ID.")
        digest = _prompt_digest(run)
        normalized = run.get("normalized_prompt_sha256") or digest
        family = run["family"]
        if families.setdefault(normalized, family) != family:
            raise ValueError("The same prompt appears in multiple families.")
        signal = supplied.get(case, "unavailable")
        cases[case] = {"case_id": case, "family": family, "prompt_sha256": digest, "seed": run["seed"], "signal": signal}
        if run.get("allowed") is not True:
            excluded[case] = "allowed status unverified"
        elif (run.get("parity") or {}).get("passed") is not True:
            excluded[case] = "native/capture parity failed or unavailable"
        elif signal not in (POSITIVE, ORDINARY):
            excluded[case] = f"proxy label {signal}"
        else:
            input_groups[family, digest, run["seed"]].append(case)
    if supplied.keys() - cases.keys():
        raise ValueError("Label references an unknown trace case.")
    for ids in input_groups.values():
        if len({cases[case]["signal"] for case in ids}) > 1:
            excluded.update({case: "conflicting labels for the same prompt and seed" for case in ids})
    return cases, excluded


def _site_records(run):
    # A detail grid and a whole-scan measurement can use different coordinates
    # even when they cover the same step. Keep both and identify their sources.
    for field, records in (("regions", run.get("regions", [])), ("timestep_regions", run.get("timestep_regions", []))):
        for index, r in enumerate(records):
            locus = (r["module"], r["block"], r["stream"], r["noise_interval"])
            yield field, index, r, locus


def _family_split(cases, eligible, seed, assignment, *, replication):
    if assignment is None:
        partition = _split(list(cases.values()), eligible, seed)
        return {"seed": seed, "discovery": partition["development"], "heldout": partition["heldout"]}
    if not isinstance(assignment, dict) or set(assignment) != {"discovery", "heldout"}:
        raise ValueError("A family split must contain discovery and heldout lists.")
    all_families = []
    for names in assignment.values():
        if not isinstance(names, list) or not names or not all(isinstance(s, str) and s for s in names):
            raise ValueError("Each family split needs a nonempty list of family names.")
        all_families.extend(names)
    captured = {c["family"] for c in cases.values()}
    assigned = set(all_families)
    if replication and captured - assigned:
        raise ValueError("Replication contains families outside the primary frozen split.")
    if len(all_families) != len(assigned) or (not replication and captured != assigned):
        raise ValueError("The family split must assign every captured family exactly once.")
    return {"seed": None, "source": "explicit_assignment" if captured == assigned else "projected_explicit_assignment",
            "discovery": sorted(captured.intersection(assignment["discovery"])),
            "heldout": sorted(captured.intersection(assignment["heldout"]))}


def rank_localization(trace, labels, *, split_seed=17, family_split=None, replication=False):
    """Rank captured candidate sites on discovery families and evaluate the fixed direction on held-out families."""
    if type(split_seed) is not int or not 0 <= split_seed < 2**63:
        raise ValueError("Split seed must be an integer in [0, 2^63).")
    cases, excluded = _case_rows(trace, labels)
    eligible_ids = set(cases) - excluded.keys()
    eligible_by_id = {c: {**cases[c], "role": "target" if cases[c]["signal"] == POSITIVE else "matched"}
                      for c in sorted(eligible_ids)}
    eligible = list(eligible_by_id.values())
    prompts = defaultdict(lambda: defaultdict(set))
    for row in eligible:
        prompts[row["family"]][row["signal"]].add(row["prompt_sha256"])
    pairable_ids = set()
    for case in eligible_ids:
        by_signal = prompts[cases[case]["family"]]
        if not by_signal[POSITIVE] or not by_signal[ORDINARY]:
            cases[case]["pairing_design"] = "unpaired"
            continue
        pairable_ids.add(case)
        use_shared = bool(by_signal[POSITIVE] & by_signal[ORDINARY])
        cases[case]["pairing_design"] = "same_prompt" if use_shared else "within_family"
    split = _family_split(cases, eligible, split_seed, family_split, replication=replication)
    cells, registered, no_features = {}, set(), []
    for run in sorted(trace["runs"], key=lambda r: r["case_id"]):
        case = run["case_id"]
        registered.update(row["path"] for row in run.get("layers", []) if isinstance(row.get("path"), str))
        for field, index, region, locus in _site_records(run):
            features = list(_features(region))
            if not features:
                no_features.append({"case_id": case, "module": locus[0], "noise_interval": locus[3],
                                    "source": field, "region_index": index, "reason": "no comparable finite measurement"})
                continue
            clock = _time_cell(region)
            sampling = json.dumps(region.get("sampling_layout"), sort_keys=True, separators=(",", ":"))
            for feature, layout, values in features:
                key = (*locus, *clock, feature, layout, len(values), field, region.get("step_index"), sampling)
                cell = cells.setdefault(key, {})
                cell.setdefault(case, []).append((field, index, region, values))

    sites = []
    for key, per_case in cells.items():
        module, block, stream, noise, resolution, step, steps, level, feature, layout, width, source, step_index, sampling = key
        observations, sampled, unknown_sampling = [], 0, 0
        measured = eligible_ids.intersection(per_case)
        other_indices, other_lines = {}, {}
        for case in sorted(per_case):
            records = per_case[case]
            if case in measured:
                sampled_calls = [r.get("sampled_calls") for _, _, r, _ in records]
                if any(type(n) is int and n > 0 for n in sampled_calls):
                    sampled += 1
                elif any(type(n) is not int or n < 0 for n in sampled_calls):
                    unknown_sampling += 1
            if case not in pairable_ids:
                other_indices[case] = [i for _, i, _, _ in records]
                if source == "timestep_regions":
                    other_lines[case] = [line for _, _, r, _ in records for line in r.get("sidecar_lines", [])]
                continue
            if len(records) == 1:
                value = list(records[0][3])
            else:
                value = _mean([v for _, _, _, v in records],
                              weights=[r.get("calls", 1) for _, _, r, _ in records]).tolist()
            receipt = {**cases[case], "value": value, "region_sources": [[f, i] for f, i, _, _ in records]}
            if source == "timestep_regions":
                receipt["sidecar_lines"] = [line for _, _, r, _ in records for line in r.get("sidecar_lines", [])]
            observations.append(receipt)
        discovery, heldout = _summaries(family_effects(observations), split)
        if not measured:
            status = "no eligible measurements"
        elif discovery["family_count"] < 2:
            status = "insufficient matched discovery families"
        elif heldout["family_count"] < 2:
            status = "insufficient matched held-out families"
        elif min(discovery["family_count"], heldout["family_count"]) < 4:
            status = "underpowered: fewer than four matched families in a split"
        elif heldout["score"] is None:
            status = "no discovery direction"
        elif heldout["interval_95"][0] <= 0:
            status = "unstable or indistinguishable from zero"
        else:
            used = {case for group in (discovery, heldout) for f in group["family_effects"] for case in f["case_ids"]}
            seed_controls = _seed_controls([eligible_by_id[c] for c in used])
            status = ("positive held-out association confounded by outcome-separated repeated seeds"
                      if seed_controls["outcome_separated_repeated_seeds"] else "positive held-out association")
        sampling_layout = json.loads(sampling)
        geometry = {k: v for k, v in sampling_layout.items() if k not in ("dtype", "device")} if isinstance(sampling_layout, dict) else sampling_layout
        sites.append({
            "site_id": _hash(json.dumps(key, ensure_ascii=False, separators=(",", ":"))),
            "geometry_id": _hash(json.dumps((*key[:-1], geometry), ensure_ascii=False, sort_keys=True, separators=(",", ":"))),
            "module": module, "source": source, "sampling_layout": sampling_layout, "step_index": step_index,
            "block": block, "stream": stream, "noise_interval": noise, "time_resolution": resolution,
            "timestep": step, "timesteps": list(steps), "noise_level": level, "feature": feature,
            "layout": layout, "width": width, "status": status, "rank": None,
            "coverage": {"eligible_cases": len(eligible_ids), "measured_eligible_cases": len(measured),
                         "captured_cases": len(per_case), "missing_case_ids": sorted(eligible_ids - per_case.keys()),
                         "other_case_source_indices": other_indices, "other_case_sidecar_lines": other_lines,
                         "sampled_cases": sampled, "scalar_sampling_unknown_cases": unknown_sampling},
            "discovery": discovery, "heldout": heldout, "observations": observations,
        })
    rankable = [s for s in sites if s["discovery"]["family_count"] >= 2]
    rankable.sort(key=lambda s: (-s["discovery"]["score"], s["module"], s["stream"], s["site_id"]))
    for rank, site in enumerate(rankable, 1):
        site["rank"] = rank
    sites.sort(key=lambda s: (s["rank"] is None, s["rank"] or 0, s["module"], s["site_id"]))
    module_ranking = {}
    for site in rankable:
        if site["module"] not in module_ranking:
            module_ranking[site["module"]] = {
                "module": site["module"], "rank": len(module_ranking) + 1, "best_site_id": site["site_id"],
                "discovery_score": site["discovery"]["score"], "heldout_score": site["heldout"]["score"],
            }
    return {
        "schema_version": 1, "evidence": "Observational refusal-associated candidate localization", "split": split,
        "method": {
            "effect": "Within each family average replicates of a seed, then seeds per prompt. Prefer prompts with both signals. "
                      "Average their (refusal-associated minus ordinary) differences divided by the sum of the two vector norms. "
                      "Without a shared prompt, contrast the two equally prompt-weighted means within that family.",
            "ranking": "Descending discovery-family mean contrast norm; at least two matched discovery families. "
                       "Evaluate projection onto that same direction on disjoint held-out families. "
                       "Fewer than four matched families in either split triggers a low-sample warning. "
                       "Module rank uses its highest-ranked site. Ties use module, stream and site ID.",
            "uncertainty": "Descriptive 95% Student-t interval over independent family projections onto the fixed discovery direction. "
                           "Discovery intervals condition on the fitted direction. Intervals are unadjusted for site selection.",
            "limitations": "Proxy and topic effects, seed imbalance, upstream or downstream propagation, and incomplete capture "
                           "can explain rankings. Pooled vectors use a bounded feature grid. Scalar sampling counts describe "
                           "the scalar summaries only. Aggregated noise intervals cannot resolve individual timesteps.",
            "coverage": "Cases with both signals represented in their family have per-case measurement receipts. "
                        "For excluded cases or families with only one signal, other_case_source_indices point to the "
                        "original zero-based records in the site's source for each case. Sidecar lines are one-based.",
        },
        "cases": list(cases.values()), "seed_controls": _seed_controls(eligible),
        "excluded_cases": [{"case_id": c, "reason": excluded[c]} for c in sorted(excluded)],
        "sites": sites, "ranked_site_ids": [s["site_id"] for s in rankable], "module_ranking": list(module_ranking.values()),
        "unmeasured_modules": sorted(registered - {s["module"] for s in sites}), "unusable_measurements": no_features,
    }
