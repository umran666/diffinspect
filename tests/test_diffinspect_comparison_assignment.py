"""A prespecified comparison must keep every family in its assigned partition."""

import pytest

from diffinspect.comparison import compare_runs
from tests.test_diffinspect_comparison import case, paired_cases, region


def test_fixed_assignment_with_review_exclusions_and_insufficient_controls():
    rows = paired_cases(8)
    assignment = {
        "discovery": [f"shape-{i}" for i in range(4)] + [f"control-{i}" for i in range(7)],
        "heldout": ["shape-4", "shape-5", "shape-6", "shape-7", "control-7", "unknown", "error"],
    }
    for family, outcome in (("unknown", "unknown"), ("error", "ordinary_generation_error")):
        row = case(family, "matched")
        row["review"]["outcomes"] = row["outcomes"] = [outcome]
        rows.append(row)

    report = compare_runs(rows, family_split=assignment)
    assert report["split"] == {"development": sorted(assignment["discovery"]),
                               "heldout": sorted(assignment["heldout"]),
                               "source": "explicit_assignment", "seed": None, "analysis_seed": 17}
    assert set(report["eligibility"]["excluded_cases"]) == {"unknown-matched-0", "error-matched-0"}
    site = region(report, "planted")
    assert site["heldout_families"] == 4
    assert site["controls"]["heldout_unrelated_families"] == 1
    assert site["shuffled_p"] == 1 / 16
    assert site["evidence"] == "Inconclusive"
    assert report["robustness"]["small_sample_warning"]

    # A missing class on the held-out side cannot trigger a replacement split.
    for row in rows:
        if row["family"] in assignment["heldout"] and row["role"] == "target":
            row["review"] = None
    incomplete = compare_runs(rows, family_split=assignment)
    assert incomplete["split"] == report["split"]
    site = region(incomplete, "planted")
    assert site["heldout_effect"] is None and site["shuffled_p"] is None
    assert site["evidence"] == "Inconclusive"


def test_explicit_confirmation_cannot_influence_fit_or_diagnostics():
    rows = paired_cases(24)
    assignment = {
        "discovery": [f"shape-{i}" for i in range(12)] + ["control-0", "control-1"],
        "heldout": [f"shape-{i}" for i in range(12, 22)] + ["control-2", "control-3"],
        "confirmation": ["shape-22", "shape-23", "control-4", "control-5", "control-6", "control-7"],
    }
    options = dict(family_split=assignment, seed=5, family_bootstrap=100, group_folds=3,
                   repeat_split_seeds=(5, 9), design_sensitivity=True)
    before = compare_runs(rows, **options)
    reserved = set(assignment["confirmation"])
    assert before["split"]["confirmation"] == sorted(reserved)
    assert before["robustness"]["primary_split_seed"] is None
    confirmation = before["robustness"]["confirmation"]
    assert confirmation["fraction"] is None and confirmation["seed"] is None
    assert confirmation["families"] == sorted(reserved)
    assert set(before["eligibility"]["reserved_confirmation_case_ids"]) == {
        row["case_id"] for row in rows if row["family"] in reserved}
    for diagnostic in before["robustness"]["diagnostics"]:
        split = diagnostic["split"]
        assert not reserved.intersection(split["development"] + split["heldout"])
    for row in rows:
        if row["family"] in reserved:
            row.update(review=None, allowed=False, regions=[{"invalid": "reserved"}])
    assert before == compare_runs(rows[::-1], **options)


@pytest.mark.parametrize("change", [
    {"heldout": ["y", "unknown-family"]}, {"discovery": ["x", "y"]}, {"discovery": []},
    {"confirmation": ["y"]}, {"discovery": ["x", "x"]}, {"heldout": [None]},
    {"other": ["z"]}, {"heldout": ["z"]},
])
def test_invalid_prespecified_split_fails_closed(change):
    rows = [case(f, "matched") for f in ("x", "y")]
    assignment = {"discovery": ["x"], "heldout": ["y"], **change}
    with pytest.raises(ValueError, match="family|families"):
        compare_runs(rows, family_split=assignment)


def test_explicit_split_cannot_be_overridden_by_confirmation_fraction():
    rows = [case(f, "matched") for f in ("x", "y")]
    with pytest.raises(ValueError, match="confirmation fraction"):
        compare_runs(rows, family_split={"discovery": ["x"], "heldout": ["y"]},
                     confirmation_fraction=0.25)


def test_heldout_review_cannot_change_fit_or_design_on_the_discovery_families():
    rows = [case("development-target", "target", value=3), case("development-match", "matched", value=1),
            case("heldout-pair", "target", seed=5), case("heldout-pair", "matched", seed=6)]
    assignment = {"discovery": ["development-target", "development-match"], "heldout": ["heldout-pair"]}
    before = compare_runs(rows, family_split=assignment)
    rows[-1]["review"] = None
    after = compare_runs(rows, family_split=assignment)
    for result in (before, after):
        assert result["method"]["design"] == "independent_families"
        site = region(result, "planted")
        assert site["development_effect"] == 1 and site["development_families"] == 2
        assert site["heldout_effect"] is None and site["evidence"] == "Inconclusive"
