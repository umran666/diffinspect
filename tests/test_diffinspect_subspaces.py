import copy

import pytest

from diffinspect.comparison import compare_runs
from tests.test_diffinspect_comparison import paired_cases


def directional_cases():
    cases = paired_cases()
    for case in cases:
        sign = 1 if case["role"] == "target" else -1
        region = case["regions"][0]
        region.update(
            mean=0,
            rms=1,
            directional=[sign, -sign],
            cfg_delta=[-sign, sign],
            directional_layout="two-channel test",
        )
    return cases


def subspace(report, feature="directional"):
    return next(r for r in report["subspaces"] if r["feature"] == feature)


def test_opposite_directions_with_identical_scalar_statistics_generalize():
    report = compare_runs(directional_cases())
    assert all(r["evidence"] == "Inconclusive" for r in report["regions"])
    for feature in ("directional", "cfg_delta"):
        record = subspace(report, feature)
        assert record["evidence"] == "Associated subspace"
        assert record["heldout_effect"] == record["development_effect"] == 1
        assert record["ci95"][0] > 0 and record["controls"]["target_vs_unrelated"] == 1
        assert record["center"] == [0, 0]
        assert set(record["development_family_ids"]).isdisjoint(
            record["heldout_family_ids"]
        )
        assert record["shuffled_p"] == 2 ** -record["heldout_families"]
        assert (
            record["adjusted_p"]
            == report["method"]["holm_hypotheses"] * record["shuffled_p"]
        )
    assert subspace(report)["direction"] == pytest.approx([2**-0.5, -(2**-0.5)])
    assert report["method"]["holm_hypotheses"] == 4


def test_direction_center_and_score_sign_are_frozen_on_development():
    cases = directional_cases()
    original = subspace(compare_runs(cases))
    for case in cases:
        if case["family"] in original["heldout_family_ids"]:
            v = case["regions"][0]["directional"]
            case["regions"][0]["directional"] = [-x for x in v]
    changed = subspace(compare_runs(cases))
    for key in ("direction", "center", "development_effect", "development_family_ids"):
        assert changed[key] == original[key]
    assert changed["heldout_effect"] == -1 and changed["evidence"] == "Inconclusive"


@pytest.mark.parametrize(
    "change",
    [
        {"directional": [0, float("nan")]},
        {"directional_layout": "whole tensor instead of conditioned batch"},
        {"directional": [1, -1, 0]},
    ],
)
def test_region_with_missing_or_incompatible_heldout_capture_cannot_pass(change):
    cases = directional_cases()
    one = subspace(compare_runs(cases))["heldout_case_ids"][0]
    case = next(r for r in cases if r["case_id"] == one)
    # A damaged repeat invalidates that case even when the first observation exists.
    case["regions"].append({**case["regions"][0], **change})
    record = subspace(compare_runs(cases))
    assert record["evidence"] == "Inconclusive"
    assert record["missing_analysis_cases"] == [one]


def test_confounder_guard_and_direct_checker_receipt_exclusion():
    cases = directional_cases()
    excluded = copy.deepcopy(cases[0])
    excluded.update(case_id="flagged", stages=[{"executed": True, "decision": "flag"}])
    cases.append(excluded)
    for case in cases:
        case["seed"] = int(case["role"] == "target")
    report = compare_runs(cases)
    assert "flagged" in report["eligibility"]["excluded_cases"]
    assert report["seed_controls"]["outcome_separated_repeated_seeds"]
    assert all(r["evidence"] == "Inconclusive" for r in report["subspaces"])


def test_legacy_traces_do_not_invent_vector_hypotheses():
    report = compare_runs(paired_cases())
    assert report["subspaces"] == []
    assert report["method"]["holm_hypotheses"] == len(report["regions"])
