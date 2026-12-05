from itertools import combinations
from math import comb

import numpy as np
import pytest
from scipy.stats import rankdata

from diffinspect.comparison import _unpaired_shuffle, compare_runs
from tests.test_diffinspect_comparison import case


@pytest.mark.parametrize("scores", [
    [0, 1, 2, 3, 4, 5, 6],
    [0, 0, 1, 1, 1, 3, 4],
    [0, 0, 0, 0, 0, 0, 0],
])
def test_independent_rank_tail_matches_exhaustive_tie_inclusive_permutations(scores):
    scores = np.array(scores)
    ranks = rankdata(scores)
    for size in range(1, len(scores)):
        selections = list(combinations(range(len(scores)), size))
        sums = np.array([ranks[list(indices)].sum() for indices in selections])
        for indices, observed in zip(selections, sums):
            mask = np.zeros(len(scores), dtype=bool)
            mask[list(indices)] = True
            p, method = _unpaired_shuffle(scores[mask], scores[~mask], 17)
            assert method.startswith("exact")
            assert p == np.count_nonzero(sums >= observed) / len(sums)


def test_independent_scan_can_recover_signal_across_205_hypotheses():
    rows = []
    for role, count in (("target", 40), ("matched", 40), ("unrelated", 4)):
        for i in range(count):
            row = case(f"{role}-{i}", role, value=10.0 if role == "target" else 0.0)
            signal, flat = row["regions"]
            row["regions"] = [signal] + [dict(flat, module=f"flat-{j}") for j in range(204)]
            rows.append(row)
    comparison = compare_runs(rows)
    assert comparison["method"]["holm_hypotheses"] == 205
    associated = [r for r in comparison["regions"] if r["evidence"] == "Associated region"]
    assert len(associated) == 1
    site = associated[0]
    assert site["module"] == "planted"
    assert site["heldout_target_families"] == site["heldout_matched_families"] == 20
    assert site["shuffled_p"] == 1 / comb(40, 20)
    assert site["adjusted_p"] == pytest.approx(205 / comb(40, 20))
    assert comparison["method"]["conservative_rank_bounds"] == 0


def test_near_perfect_tied_tail_counts_more_than_64_bits_exactly():
    # A target receives 49 of the 50 high values. The inclusive tail contains
    # the complete separation and every choice of one high/low pair to exchange.
    target = np.r_[np.ones(49), 0.0]
    matched = 1 - target
    p, method = _unpaired_shuffle(target, matched, 17)
    assert method.startswith("exact")
    assert p == (1 + 50 * 50) / comb(100, 50)


def test_large_cohort_fallback_bounds_the_exact_conditional_tail(monkeypatch):
    import diffinspect.comparison as comparison

    monkeypatch.setattr(comparison, "_RANK_COUNT_WORK", 0)
    scores = np.array([1, 1, 1, 2, 3, 3, 8, 9, 9])
    ranks = rankdata(scores)
    seen_bound = False
    for size in (3, 6):
        groups = list(combinations(range(len(scores)), size))
        sums = np.array([ranks[list(group)].sum() for group in groups])
        for group, observed in zip(groups, sums):
            mask = np.zeros(len(scores), dtype=bool)
            mask[list(group)] = True
            actual, method = _unpaired_shuffle(scores[mask], scores[~mask], 17)
            exact = np.count_nonzero(sums >= observed) / len(sums)
            assert exact <= actual <= 1
            seen_bound |= "bound" in method
    assert seen_bound
