"""An explicit development split fixes the scalar statistic before held-out evaluation."""

from copy import deepcopy

from diffinspect.comparison import compare_runs
from tests.test_diffinspect_comparison import case, region


def scalar_cases():
    split = {"discovery": ["d0", "d1"], "heldout": ["h0", "h1"]}
    rows = []
    for index, family in enumerate(split["discovery"] + split["heldout"]):
        for offset, role in enumerate(("matched", "target")):
            row = case(family, role, seed=index * 2 + offset, value=0)
            for item in row["regions"]:
                item.update(minimum=-2, maximum=9 if item["module"] == "planted" and role == "target" else 2)
            rows.append(row)
    return rows, split


def test_other_heldout_site_and_unused_scalar_leave_a_frozen_evaluation_unchanged():
    rows, split = scalar_cases()
    heldout = rows[-1]
    heldout["regions"].append({**heldout["regions"][1], "module": "heldout-only"})
    original = compare_runs(rows, family_split=split)
    selected = region(original, "planted")
    assert selected["feature"] == "maximum" and selected["development_effect"] == selected["heldout_effect"] == 1
    del heldout["regions"][1]["maximum"]
    # The selected statistic is finite even though a different one is missing on a repeated step.
    heldout["regions"].append({**heldout["regions"][0], "minimum": None})

    result = compare_runs(rows, family_split=split)
    assert region(result, "planted") == selected
    assert result["method"]["features_considered"] == ["mean", "rms", "minimum", "maximum"]
    assert region(result, "heldout-only")["evidence"] == "Inconclusive"
    assert heldout["case_id"] in region(result, "flat")["heldout_case_ids"]


def test_missing_frozen_feature_on_any_step_is_disclosed_without_switching_statistics():
    rows, split = scalar_cases()
    original = region(compare_runs(rows, family_split=split), "planted")
    heldout = rows[-1]
    step = deepcopy(heldout["regions"][0])
    del step["maximum"]
    heldout["regions"].append(step)

    result = region(compare_runs(rows, family_split=split), "planted")
    assert result["feature"] == original["feature"] == "maximum"
    assert result["direction"] == original["direction"] == 1
    assert result["development_case_ids"] == original["development_case_ids"]
    assert result["missing_analysis_cases"] == [heldout["case_id"]]
    assert result["heldout_family_ids"] == ["h0"] and result["heldout_effect"] == 1
    assert result["evidence"] == "Inconclusive"

    for row in rows:
        if row["family"] == "h0" and row["role"] == "target":
            row["regions"][0]["maximum"] = float("nan")
    absent = region(compare_runs(rows, family_split=split), "planted")
    assert absent["feature"] == "maximum" and absent["development_effect"] == 1
    assert absent["heldout_family_ids"] == [] and absent["heldout_effect"] is None and absent["shuffled_p"] is None


def test_automatic_split_keeps_legacy_scalar_schema_and_heldout_cannot_expand_explicit_schema():
    rows, split = scalar_cases()
    del rows[-1]["regions"][1]["maximum"]
    assert compare_runs(rows)["method"]["features_considered"] == ["mean", "rms"]
    del rows[0]["regions"][1]["maximum"]
    result = compare_runs(rows, family_split=split)
    assert result["method"]["features_considered"] == ["mean", "rms"]
    assert region(result, "planted")["feature"] == "mean"
