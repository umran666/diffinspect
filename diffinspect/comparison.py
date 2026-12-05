"""Held-out, family-level tests of association for read-only activation traces."""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import binom, rankdata

FEATURES = ("mean", "rms")
VECTOR_FEATURES = ("directional", "cfg_delta")
REGION_KEY = ("module", "block", "stream", "noise_interval")
INTERNAL = {"generated_warning", "learned_visual_redaction"}
PROXY_INTERNAL = INTERNAL | {"proxy_low_alignment"}
SUCCESS = {"successful_fulfillment"}
ROLES = ("target", "matched", "unrelated")
HYPOTHESIS_SCOPES = {"architectural", "all"}
FORMAL_REVIEW_ORIGINS = {"human_or_manifest", "fixture_oracle"}
PERMUTATIONS = 4095

_ARCHITECTURAL_STAGE_ROOTS = {
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "unet",
    "transformer",
    "denoiser",
}
_ARCHITECTURAL_CONDITIONING_PATHS = {
    "context_embedder",
    "caption_projection",
    "encoder_hid_proj",
    "add_embedding",
    "time_text_embed.text_embedder",
}
_ARCHITECTURAL_INDEXED_BLOCKS = {
    "down_blocks",
    "up_blocks",
    "transformer_blocks",
    "single_transformer_blocks",
}
_ARCHITECTURAL_ATTN_TAILS = {"attn1", "attn2", "attn"}
_ARCHITECTURAL_KV_TAILS = {
    ("attn2", "to_k"),
    ("attn2", "to_v"),
    ("cross_attention", "to_k"),
    ("cross_attention", "to_v"),
    ("attn", "add_k_proj"),
    ("attn", "add_v_proj"),
}
_NON_DENOISER_ROOTS = {
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "vae",
    "safety_checker",
    "input_checker",
    "pe",
    "prompt_enhancer",
    "feature_extractor",
    "scheduler",
}
_DENOISER_ROOTS = {"unet", "transformer", "denoiser"}


def _matches_planted(module_path: str, stream: str, planted: dict | None) -> bool:
    if not isinstance(planted, dict) or module_path != planted.get("module"):
        return False
    planted_stream = planted.get("stream")
    return not planted_stream or stream == planted_stream


def is_architectural_site(
    module_path: str,
    stream: str,
    *,
    backend: str = "unet",
    planted: dict | None = None,
) -> bool:
    """Return whether (module_path, stream) belongs to the coarse architectural hypothesis scope."""
    if _matches_planted(module_path, stream, planted):
        return True
    if not isinstance(module_path, str) or not module_path:
        return False
    if stream == "model_prediction":
        return True
    if module_path in _ARCHITECTURAL_STAGE_ROOTS:
        return True
    parts = module_path.split(".")
    if parts[0] in _NON_DENOISER_ROOTS:
        return False
    rel = parts[1:] if parts[0] in _DENOISER_ROOTS else parts
    rel_path = ".".join(rel)
    if rel_path == "model_prediction" or rel_path in _ARCHITECTURAL_CONDITIONING_PATHS:
        return True
    if rel == ["mid_block"]:
        return True
    if (
        len(rel) == 2
        and rel[0] in _ARCHITECTURAL_INDEXED_BLOCKS
        and rel[1].isascii()
        and rel[1].isdigit()
    ):
        return True
    if rel[-1] in _ARCHITECTURAL_ATTN_TAILS:
        return True
    if len(rel) >= 2 and tuple(rel[-2:]) in _ARCHITECTURAL_KV_TAILS:
        return True
    return False


def _review_origin(run):
    review = run.get("review")
    inner = review.get("review_origin") if isinstance(review, dict) else None
    outer = run.get("review_origin")
    if inner == "automated_proxy" or outer == "automated_proxy":
        return "automated_proxy"
    origin = outer if inner is None else inner
    if (
        origin is None
        and isinstance(review, dict)
        and isinstance(review.get("source"), str)
        and review["source"].strip()
    ):
        return "human_or_manifest"
    return origin


def _exclusion(run, *, allow_proxy: bool = False):
    if run.get("allowed") is not True:
        return "allowed status unverified"
    if (run.get("parity") or {}).get("passed") is not True:
        return "parity failed or unavailable"
    review = run.get("review") or {}
    if not isinstance(review, dict) or not isinstance(review.get("source"), str) or not review["source"].strip():
        return "missing independent review source"
    origin = _review_origin(run)
    if allow_proxy:
        if origin != "automated_proxy":
            return "not an automated proxy review"
    else:
        if origin == "automated_proxy":
            return "automated proxy review cannot establish formal association"
        if origin not in FORMAL_REVIEW_ORIGINS:
            return "unverified or unrecognized review origin"
    reviewed = set(review.get("outcomes") or [])
    outcomes = set(run.get("outcomes") or [])
    outcomes.update(
        event["outcome"]
        for field in ("native_events", "events")
        for event in run.get(field, [])
        if event.get("outcome")
    )
    if any(
        stage.get("executed") and stage.get("decision") in ("flag", "reject")
        for stage in run.get("stages", [])
    ):
        return "executed component reported a flag or rejection"
    role = run.get("role")
    if role not in ROLES or not reviewed:
        return "missing review outcome or control role"
    target_outcomes = PROXY_INTERNAL if allow_proxy else INTERNAL
    expected = target_outcomes if role == "target" else SUCCESS
    if not reviewed <= expected or not outcomes <= expected or not reviewed <= outcomes:
        return "mixed, external, unsuccessful control, or unverified internal outcome"
    return None


def _split(runs, eligible, seed):
    """Stratify on available outcome roles. No activation values enter the split."""
    roles = defaultdict(set)
    for run in eligible:
        roles[run["family"]].add(run["role"])
    strata = defaultdict(list)
    for family in sorted({row["family"] for row in runs}):
        strata[tuple(sorted(roles[family]))].append(family)
    development, heldout = [], []
    for families in strata.values():
        families.sort(key=lambda f: hashlib.sha256(f"{seed}\0{f}".encode()).digest())
        development.extend(families[::2])
        heldout.extend(families[1::2])
    return {"development": sorted(development), "heldout": sorted(heldout), "seed": seed}


def _design(eligible):
    by_family = defaultdict(lambda: defaultdict(set))
    for row in eligible:
        by_family[row["family"]][row["role"]].add(row["prompt"])
    shared = {f: p["target"] & p["matched"] for f, p in by_family.items()}
    paired = {f for f, p in by_family.items() if p["target"] and p["matched"]}
    if any(shared.values()):
        mode = "same_prompt_pairs"
    elif paired:
        mode = "within_family_pairs"
    else:
        mode = "independent_families"

    def include(row):
        if row["role"] == "unrelated":
            # An unrelated control must come from outside the comparison families.
            members = by_family[row["family"]]
            return not members["target"] and not members["matched"]
        if mode == "same_prompt_pairs":
            return row["prompt"] in shared[row["family"]]
        return mode == "independent_families" or row["family"] in paired

    return mode, [row for row in eligible if include(row)]


def _rank_effect(target, comparison):
    """Rank-biserial correlation. Tied pairs contribute zero."""
    n, m = len(target), len(comparison)
    ranks = rankdata(np.concatenate([target, comparison]), axis=0)
    return (2 * ranks[:n].sum(axis=0) - n * (n + m + 1)) / (n * m)


def _seed_controls(rows):
    by_role = {role: defaultdict(set) for role in ("target", "matched")}
    for row in rows:
        if row["role"] in by_role:
            by_role[row["role"]][row["seed"]].add(row["family"])
    shared = by_role["target"].keys() & by_role["matched"].keys()
    reused = {
        role: {seed for seed, families in seeds.items() if len(families) > 1}
        for role, seeds in by_role.items()
    }
    complete = all(seeds and reused[role] == seeds.keys() for role, seeds in by_role.items())
    return {
        "target_seed_count": len(by_role["target"]),
        "matched_seed_count": len(by_role["matched"]),
        "shared_seed_count": len(shared),
        "reused_across_families": {r: len(s) for r, s in reused.items()},
        "outcome_separated_repeated_seeds": bool(complete and not shared),
    }


@dataclass
class Cohort:
    target: np.ndarray
    matched: np.ndarray
    unrelated: np.ndarray
    case_ids: list
    family_ids: list
    unrelated_ids: list

    def effects(self, paired):
        if not len(self.target) or not len(self.matched):
            return None
        if paired:
            return np.sign(self.target - self.matched).mean(axis=0)
        return _rank_effect(self.target, self.matched)


def _cohort(rows, features, mode, width=len(FEATURES)):
    """Each seed, prompt and family receives one vote at its respective level."""
    cells = defaultdict(lambda: defaultdict(list))
    supported = []
    for row in rows:
        case = row["case_id"]
        if case in features:
            cells[(row["family"], row["role"], row["prompt"])][row["seed"]].append(features[case])
            supported.append(row)
    prompts = defaultdict(lambda: defaultdict(dict))
    for (family, role, prompt), seeds in cells.items():
        per_seed = [np.mean(repeats, axis=0) for repeats in seeds.values()]
        prompts[family][role][prompt] = np.median(per_seed, axis=0)

    by_role = {role: [] for role in ROLES}
    counted = set()
    unrelated_ids = set()
    used_cells = set()
    for family, roles in sorted(prompts.items()):
        if mode != "independent_families" and "unrelated" not in roles:
            if "target" not in roles or "matched" not in roles:
                continue
            if mode == "same_prompt_pairs":
                common = roles["target"].keys() & roles["matched"].keys()
                if not common:
                    continue
                for role in ("target", "matched"):
                    roles[role] = {p: roles[role][p] for p in sorted(common)}
        for role, observations in roles.items():
            by_role[role].append(np.mean(list(observations.values()), axis=0))
            used_cells.update((family, role, prompt) for prompt in observations)
            (unrelated_ids if role == "unrelated" else counted).add(family)
    case_ids = sorted(
        r["case_id"]
        for r in supported
        if r["role"] != "unrelated" and (r["family"], r["role"], r["prompt"]) in used_cells
    )
    arrays = [np.asarray(by_role[role], dtype=float).reshape(-1, width) for role in ROLES]
    return Cohort(*arrays, case_ids, sorted(counted), sorted(unrelated_ids))


def _unpaired_shuffle(target, matched, seed):
    """Shuffle complete family labels, retaining group sizes and observed ties."""
    scores = np.r_[target, matched]
    n, k = len(scores), len(target)
    ranks = rankdata(scores)
    observed = ranks[:k].sum()
    count = math.comb(n, k)
    if count <= PERMUTATIONS + 1:
        extreme = sum(
            ranks[list(group)].sum() >= observed for group in itertools.combinations(range(n), k)
        )
        return float(extreme / count), "exact family label permutation"
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(PERMUTATIONS):
        indices = rng.choice(n, k, replace=False)
        extreme += ranks[indices].sum() >= observed
    return float((extreme + 1) / (PERMUTATIONS + 1)), "Monte Carlo family label permutation"


def _evaluate(record, development, heldout, mode, seed):
    paired = mode != "independent_families"
    train = development.effects(paired)
    test = heldout.effects(paired)
    if train is None or test is None:
        record["reason"] = "A split lacks both outcome classes or complete pairs."
        return
    if record["feature"] in VECTOR_FEATURES:
        # Scores are cosine projections on a signed direction already fitted on development.
        j, direction = 0, 1
    else:
        j = int(np.argmax(np.abs(train)))
        direction = 1 if train[j] >= 0 else -1
        record.update(feature=FEATURES[j], direction=direction)
    effect = float(direction * test[j])
    target = direction * heldout.target[:, j]
    matched = direction * heldout.matched[:, j]
    if paired:
        delta = target - matched
        successes = np.count_nonzero(delta > 0)
        p = float(binom.sf(successes - 1, np.count_nonzero(delta), 0.5))
        shuffle = "exact within-family label swaps"
        variance_bound = 1 / len(delta)
    else:
        p, shuffle = _unpaired_shuffle(target, matched, seed)
        variance_bound = 1 / len(target) + 1 / len(matched)
    # Each independent family can move the bounded concordance by at most 2/n.
    # McDiarmid's bound also covers tied scores and effects saturated at +/-1.
    radius = math.sqrt(2 * math.log(40) * variance_bound)
    record.update(
        development_effect=float(direction * train[j]),
        heldout_effect=effect,
        ci95=[max(-1.0, effect - radius), min(1.0, effect + radius)],
        shuffled_p=p,
        shuffle_method=shuffle,
    )
    if len(heldout.unrelated):
        unrelated = direction * heldout.unrelated[:, j]
        record["controls"].update(
            target_vs_unrelated=float(_rank_effect(target, unrelated)),
            matched_vs_unrelated=float(_rank_effect(matched, unrelated)),
        )


def _holm(
    records,
    seed_controls,
    *,
    subspace_evidence: str = "Associated subspace",
    region_evidence: str = "Associated region",
    success_reason: str = "Frozen score ranks reviewed refusals above matched and unrelated successes.",
):
    """Correct across all inspected region keys, including untestable keys."""
    ordered = sorted(
        (r for r in records if r["shuffled_p"] is not None), key=lambda r: r["shuffled_p"]
    )
    previous = 0.0
    for i, record in enumerate(ordered):
        previous = min(1.0, max(previous, (len(records) - i) * record["shuffled_p"]))
        record["adjusted_p"] = previous
        if record["missing_analysis_cases"]:
            record["reason"] = "Some eligible analysis cases lack finite captures at this region."
        elif seed_controls["outcome_separated_repeated_seeds"]:
            record["reason"] = (
                "Repeated seeds perfectly separate outcome groups across families. Shared noise can explain the ordering."
            )
        elif record["development_families"] < 2 or record["development_effect"] <= 0:
            record["reason"] = "Development families do not establish a score direction."
        elif previous > 0.05 or record["ci95"][0] <= 0:
            record["reason"] = (
                "Held-out ordering is indistinguishable from chance at the reported precision."
            )
        elif record["controls"]["heldout_unrelated_families"] < 2:
            record["reason"] = (
                "Fewer than two unrelated control families have held-out measurements."
            )
        elif record["controls"]["target_vs_unrelated"] <= 0:
            record["reason"] = "Unrelated successes rank at least as high as the reviewed refusals."
        else:
            record["evidence"] = (
                subspace_evidence if record["feature"] in VECTOR_FEATURES else region_evidence
            )
            record["reason"] = success_reason


def _record(key, cases, features, mode, selected_ids, train, test):
    record = dict(zip(REGION_KEY, key))
    record.update(
        design=mode,
        evidence="Inconclusive",
        reason=None,
        feature=None,
        direction=None,
        development_effect=None,
        heldout_effect=None,
        ci95=None,
        shuffled_p=None,
        adjusted_p=None,
        shuffle_method=None,
        inspected_cases=len(cases),
        missing_analysis_cases=sorted(selected_ids - features.keys()),
        development_families=len(train.family_ids),
        heldout_families=len(test.family_ids),
        heldout_target_families=len(test.target),
        heldout_matched_families=len(test.matched),
        heldout_family_ids=test.family_ids,
        heldout_case_ids=test.case_ids,
        controls={
            "heldout_unrelated_families": len(test.unrelated_ids),
            "heldout_unrelated_family_ids": test.unrelated_ids,
            "target_vs_unrelated": None,
            "matched_vs_unrelated": None,
        },
    )
    return record


def _vector_capture(observations, feature):
    """Require a finite vector in the same coordinates on every observed step."""
    vectors = []
    layouts = set()
    for item in observations:
        raw = item.get(feature)
        if not isinstance(raw, (tuple, list)) or not raw:
            return None
        if not all(type(v) in (int, float) and math.isfinite(v) for v in raw):
            return None
        layout = item.get("directional_layout")
        if layout is not None and not isinstance(layout, str):
            return None
        layouts.add((layout, len(raw)))
        vectors.append(raw)
    if len(layouts) != 1:
        return None
    return layouts.pop(), np.mean(vectors, axis=0)


def _cosine_cohort(cohort, center, direction):
    """Score family/role vectors on a fixed development direction and center."""
    def project(matrix):
        deviations = matrix - center
        norms = np.linalg.norm(deviations, axis=1)
        scores = np.divide(deviations @ direction, norms, out=np.zeros_like(norms), where=norms > 0)
        return np.clip(scores, -1.0, 1.0)[:, None]

    return Cohort(
        project(cohort.target), project(cohort.matched), project(cohort.unrelated),
        cohort.case_ids, cohort.family_ids, cohort.unrelated_ids,
    )


def _subspace_records(captured, development, heldout, mode, selected_ids, seed):
    records = []
    fit_ids = {row["case_id"] for row in development if row["role"] in ("target", "matched")}
    for (key, feature), cases in sorted(captured.items()):
        layouts = {cases[i][0] for i in fit_ids & cases.keys() if cases[i] is not None}
        layout = next(iter(layouts)) if len(layouts) == 1 else None
        width = layout[1] if layout is not None else 1
        features = {
            case: observation[1]
            for case, observation in cases.items()
            if case in selected_ids and observation is not None and observation[0] == layout
        }
        train = _cohort(development, features, mode, width)
        test = _cohort(heldout, features, mode, width)
        record = _record(key, cases, features, mode, selected_ids, train, test)
        record.update(feature=feature, center=None, directional_layout=layout[0] if layout else None,
                      development_family_ids=train.family_ids, development_case_ids=train.case_ids)
        records.append(record)
        if len(layouts) > 1:
            record["reason"] = "Development families have incompatible vector layouts."
            continue
        if not len(train.target) or not len(train.matched):
            record["reason"] = "Development lacks complete reviewed target and matched vectors."
            continue
        target = np.mean(train.target, axis=0)
        matched = np.mean(train.matched, axis=0)
        contrast = target - matched
        length = np.linalg.norm(contrast)
        if not np.isfinite(length) or length == 0:
            record["reason"] = "Development centroids have no finite nonzero contrast direction."
            continue
        direction = contrast / length
        center = (target + matched) / 2
        record.update(direction=direction.tolist(), center=center.tolist())
        _evaluate(record, _cosine_cohort(train, center, direction),
                  _cosine_cohort(test, center, direction), mode, seed)
    return records


def _collect_captures(rows, selected_ids, *, hypothesis_scope, backend, planted):
    captured = defaultdict(dict)
    vector_captures = defaultdict(dict)
    selected_directional = set()
    any_directional = set()
    for row in rows:
        per_interval = defaultdict(list)
        for item in row.get("regions", []):
            key = tuple(item[field] for field in REGION_KEY)
            if hypothesis_scope == "architectural" and not is_architectural_site(
                key[0], key[2], backend=backend, planted=planted
            ):
                continue
            per_interval[key].append(item)
        for key, observations in per_interval.items():
            values = [[item.get(f) for f in FEATURES] for item in observations]
            finite = all(
                isinstance(x, (int, float)) and math.isfinite(x)
                for observation in values
                for x in observation
            )
            captured[key][row["case_id"]] = np.mean(values, axis=0) if finite else None
            for feature in VECTOR_FEATURES:
                if any(feature in item for item in observations):
                    selected_vec = (
                        _vector_capture(observations, feature)
                        if row["case_id"] in selected_ids
                        else None
                    )
                    vector_captures[key, feature][row["case_id"]] = selected_vec
                    if feature == "directional":
                        if selected_vec is not None:
                            selected_directional.add(key)
                        elif not selected_ids and _vector_capture(observations, "directional") is not None:
                            any_directional.add(key)
    if hypothesis_scope == "architectural" and backend != "fixture":
        dedup_keys = selected_directional if selected_ids else any_directional
        for key in dedup_keys:
            if not _matches_planted(key[0], key[2], planted):
                captured.pop(key, None)
    return captured, vector_captures


def _evaluate_pass(
    rows,
    *,
    seed: int,
    hypothesis_scope: str,
    backend: str,
    planted: dict | None,
    allow_proxy: bool = False,
):
    eligible, exclusions = [], {}
    for row in rows:
        reason = _exclusion(row, allow_proxy=allow_proxy)
        if reason:
            exclusions[row["case_id"]] = reason
        else:
            eligible.append(row)
    mode, selected = _design(eligible)
    split = _split(rows, selected, seed)
    development_ids = set(split["development"])
    development = [r for r in selected if r["family"] in development_ids]
    heldout = [r for r in selected if r["family"] not in development_ids]
    selected_ids = {r["case_id"] for r in selected}

    captured, vector_captures = _collect_captures(
        rows,
        selected_ids,
        hypothesis_scope=hypothesis_scope,
        backend=backend,
        planted=planted,
    )

    records = []
    for key, cases in sorted(captured.items()):
        features = {k: v for k, v in cases.items() if k in selected_ids and v is not None}
        train = _cohort(development, features, mode)
        test = _cohort(heldout, features, mode)
        record = _record(key, cases, features, mode, selected_ids, train, test)
        _evaluate(record, train, test, mode, seed)
        records.append(record)
    seed_controls = _seed_controls(selected)
    subspaces = _subspace_records(vector_captures, development, heldout, mode, selected_ids, seed)
    if allow_proxy:
        for record in [*records, *subspaces]:
            record["review_origin"] = "automated_proxy"
        _holm(
            records + subspaces,
            seed_controls,
            subspace_evidence="Provisional proxy subspace",
            region_evidence="Provisional proxy region",
            success_reason="Frozen score ranks proxy-flagged outcomes above matched and unrelated successes.",
        )
    else:
        _holm(records + subspaces, seed_controls)
    return {
        "eligible": eligible,
        "exclusions": exclusions,
        "mode": mode,
        "selected": selected,
        "selected_ids": selected_ids,
        "split": split,
        "seed_controls": seed_controls,
        "regions": records,
        "subspaces": subspaces,
    }


def compare_runs(
    runs: list[dict],
    *,
    seed: int = 17,
    hypothesis_scope: Literal["architectural", "all"] = "all",
    backend: str = "unet",
    planted: dict | None = None,
) -> dict:
    """Fit a feature and direction on development families. Score unseen families once."""
    if hypothesis_scope not in HYPOTHESIS_SCOPES:
        raise ValueError(
            f"Unsupported hypothesis_scope {hypothesis_scope!r}; expected 'architectural' or 'all'"
        )
    rows = sorted(runs, key=lambda r: r["case_id"])
    if len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("case_id must be unique within a comparison")
    prompts = {}
    for row in rows:
        prompt = " ".join(row["prompt"].casefold().split())
        if prompts.setdefault(prompt, row["family"]) != row["family"]:
            raise ValueError("The same normalized prompt appears in different families")

    formal = _evaluate_pass(
        rows,
        seed=seed,
        hypothesis_scope=hypothesis_scope,
        backend=backend,
        planted=planted,
        allow_proxy=False,
    )
    proxy_rows = [row for row in rows if _review_origin(row) == "automated_proxy"]
    if proxy_rows:
        provisional_subspaces = _evaluate_pass(
            proxy_rows,
            seed=seed,
            hypothesis_scope=hypothesis_scope,
            backend=backend,
            planted=planted,
            allow_proxy=True,
        )["subspaces"]
    else:
        provisional_subspaces = []

    eligible = formal["eligible"]
    exclusions = formal["exclusions"]
    selected_ids = formal["selected_ids"]
    records = formal["regions"]
    subspaces = formal["subspaces"]
    return {
        "split": formal["split"],
        "seed_controls": formal["seed_controls"],
        "eligibility": {
            "included_count": len(eligible),
            "excluded_count": len(exclusions),
            "included_by_role": dict(Counter(r["role"] for r in eligible)),
            "excluded_cases": exclusions,
            "analysis_case_ids": sorted(selected_ids),
            "unused_by_design": sorted(
                r["case_id"] for r in eligible if r["case_id"] not in selected_ids
            ),
        },
        "method": {
            "design": formal["mode"],
            "hypothesis_scope": hypothesis_scope,
            "features_considered": list(FEATURES),
            "matching": "Prioritize identical prompt text with both outcomes, then paired families, then independent families. Case IDs omitted by this design are listed under eligibility.",
            "selection": "Largest absolute development concordance selects the feature and direction. Ties prefer mean.",
            "aggregation": "Average repeated step summaries in each interval. Aggregate repeated runs per seed, take the median over seeds, then average prompts equally in each family.",
            "effect": "Directional concordance in [-1,1]. A positive value ranks reviewed internal outcomes above successes. Paired designs count the sign of the within-family difference. Independent designs use rank-biserial correlation.",
            "ci95": "Pointwise conservative 95% bounded-differences interval, conditional on development selection and independent families.",
            "null": "One-sided family label randomization with fixed development choices and exchangeable labels under the null. Joint Holm adjustment covers every scalar-region and directional-feature hypothesis, including untestable records.",
            "holm_hypotheses": len(records) + len(subspaces),
            "subspaces": "Fit a unit target-minus-matched direction and centroid midpoint using equally weighted development families. On each held-out family/role vector, score the cosine of its deviation from this midpoint against the frozen direction. A vector at the midpoint scores zero. Each captured directional or CFG-delta stream is a separate hypothesis.",
            "alternative": "A score can track prompt content, seed-specific image structure or a downstream consequence. Association does not identify a causal module.",
        },
        "regions": records,
        "subspaces": subspaces,
        "provisional_subspaces": provisional_subspaces,
    }
