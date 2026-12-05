"""Prespecified family partitions and descriptive sensitivity analyses."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict


def validate_design(seed, repeats, folds, fraction, draws):
    seeds = (seed, *repeats)
    if any(type(s) is not int or not 0 <= s < 2**63 for s in seeds):
        raise ValueError("Split seeds must be nonnegative integers below 2**63.")
    if len(repeats) > 16 or len(set(seeds)) != len(seeds):
        raise ValueError("Use up to 16 distinct additional split seeds, different from the primary seed.")
    if type(folds) is not int or folds not in (0, *range(2, 17)):
        raise ValueError("Use 2–16 group folds, or 0 to omit cross-validation.")
    if not math.isfinite(fraction) or not 0 <= fraction <= 0.5:
        raise ValueError("Confirmation fraction must lie between 0 and 0.5.")
    if type(draws) is not int or not (draws == 0 or 100 <= draws <= 10000):
        raise ValueError("Use 100–10000 family bootstrap draws, or 0 to omit the bootstrap.")


def _order(families, seed, domain):
    return sorted(families, key=lambda f: hashlib.sha256(f"{domain}\0{seed}\0{f}".encode()).digest())


def reserve(rows, fraction, seed):
    families = {r["family"] for r in rows}
    count = math.ceil(len(families) * fraction)
    return set(_order(families, seed, "confirmation")[:count]) if count else set()


def cohort_counts(rows, families=None):
    chosen = [r for r in rows if families is None or r["family"] in families]
    outcome_families = {r["family"] for r in chosen if r["role"] != "unrelated"}
    return {
        "cases": len(chosen),
        "delivered_images": sum(bool(r.get("native_image")) for r in chosen),
        "unique_image_digests": len({r["native_image"]["sha256"] for r in chosen if (r.get("native_image") or {}).get("sha256")}),
        "distinct_prompts": len({r["prompt"] for r in chosen}),
        "distinct_seeds": len({r["seed"] for r in chosen}),
        "independent_families": len({r["family"] for r in chosen}),
        "target_or_matched_families": len(outcome_families),
        "families_by_role": {role: len({r["family"] for r in chosen if r["role"] == role})
                             for role in ("target", "matched", "unrelated")},
    }


def _folds(rows, selected, k, seed):
    families = {r["family"] for r in rows}
    roles = defaultdict(set)
    for row in selected:
        roles[row["family"]].add(row["role"])
    strata = defaultdict(list)
    for family in families:
        strata[tuple(sorted(roles[family]))].append(family)
    heldouts = [set() for _ in range(k)]
    offset = 0
    for key in sorted(strata):
        ordered = _order(strata[key], seed, "cross-validation")
        for index, family in enumerate(ordered):
            heldouts[(offset + index) % k].add(family)
        offset += len(ordered)
    return [{"seed": seed, "development": sorted(families - fold), "heldout": sorted(fold)}
            for fold in heldouts]


def _diagnostic(name, selected, tables, mode, split):
    from .comparison import _fit, _seed_controls

    regions, vectors = _fit(tables, selected, mode, split, inference=False)
    seed_check = _seed_controls(selected)
    scores = []
    for r in regions + vectors:
        complete = not r["missing_analysis_cases"] and r["heldout_effect"] is not None
        measured = r["heldout_effect"] if complete else None
        scores.append({
            "module": r["module"], "block": r["block"], "stream": r["stream"],
            "noise_interval": r["noise_interval"], "feature": r["feature"],
            "development_effect": r["development_effect"], "heldout_effect": measured,
            "heldout_families": r["heldout_families"],
            "matched_vs_unrelated": r["controls"]["matched_vs_unrelated"],
            "target_vs_unrelated": r["controls"]["target_vs_unrelated"],
            "missing_case_count": len(r["missing_analysis_cases"]),
            "unavailable_reason": None if complete else r["reason"] or "Missing eligible measurements.",
        })
    return {
        "name": name, "design": mode, "split": split, "scores": scores, "seed_controls": seed_check,
        "development_counts": cohort_counts(selected, set(split["development"])),
        "heldout_counts": cohort_counts(selected, set(split["heldout"])),
    }


def diagnose(rows, eligible, selected, tables, mode, split, repeats, folds, fraction,
             draws, design_sensitivity, primary_records):
    from .comparison import _design, _split

    seed = split["seed"]
    diagnostics = [
        _diagnostic(f"repeat-{s}", selected, tables, mode, _split(rows, selected, s)) for s in repeats
    ]
    fold_status = "not requested"
    if folds:
        eligible_families = {r["family"] for r in selected if r["role"] in ("matched", "target")}
        if len(eligible_families) < folds:
            fold_status = "inconclusive: fewer target/matched families than requested folds"
        else:
            fold_status = "computed"
            for i, part in enumerate(_folds(rows, selected, folds, seed)):
                diagnostics.append(_diagnostic(f"group-fold-{i+1}", selected, tables, mode, part))
    if design_sensitivity:
        for candidate in ("same_prompt_pairs", "within_family_pairs", "independent_families"):
            _, subjects = _design(eligible, candidate)
            diagnostics.append(_diagnostic(f"design-{candidate}", subjects, tables, candidate, split))

    observed = defaultdict(list)
    score_sets = [d["scores"] for d in diagnostics if not d["name"].startswith("design-")]
    if score_sets:
        score_sets.insert(0, [r for r in primary_records if not r["missing_analysis_cases"]])
    for scores in score_sets:
        for result in scores:
            key = tuple(result[k] for k in ("module", "block", "stream", "noise_interval"))
            feature = result["feature"]
            key += (feature if feature in ("directional", "cfg_delta") else "scalar",)
            if result["heldout_effect"] is not None:
                observed[key].append(result["heldout_effect"])
    stability = [
        dict(zip(("module", "block", "stream", "noise_interval", "score_type"), key),
             observed_splits=len(values), minimum=min(values), maximum=max(values),
             sign_changed=min(values) < 0 < max(values))
        for key, values in sorted(observed.items())
    ]
    heldout_counts = cohort_counts(selected, set(split["heldout"]))
    roles = heldout_counts["families_by_role"]
    if min(roles.values()) < 2:
        warning = "Underpowered. Fewer than two held-out families in at least one role."
    else:
        variance_bound = 1 / roles["target"]
        if mode == "independent_families":
            variance_bound += 1 / roles["matched"]
        warning = ("Underpowered. Even unanimous held-out ordering cannot clear the conservative interval gate."
                   if 2 * math.log(40) * variance_bound >= 1 else None)
    return {
        "primary_split_seed": seed, "repeat_split_seeds": list(repeats), "group_folds": folds,
        "group_folds_status": fold_status, "family_bootstrap_draws": draws,
        "bootstrap_unit": "paired families jointly, or whole families within each independent role",
        "primary_counts": {"all_analysis": cohort_counts(selected), "heldout": heldout_counts},
        "small_sample_warning": warning,
        "confirmation": {"fraction": fraction, "seed": seed, "families": split.get("confirmation", []),
                         "assignment": "SHA-256 order of family IDs before reading outcomes or activations"},
        "diagnostics": diagnostics, "split_sensitivity": stability,
        "inference": "Only the prespecified primary holdout issues association labels and jointly Holm-adjusted p-values. Repeated splits, grouped folds and alternative cohort designs are descriptive and cannot promote candidates.",
        "uncertainty": "A percentile bootstrap is conditional on the primary development fit. The conservative bounded-differences interval remains the evidence gate, including when observed outcomes are unanimous.",
    }
