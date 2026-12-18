"""Unit tests for the Run 3 report append/delta helpers."""

from __future__ import annotations

from benchmarks.accuracy import fixtures, m2b_run3


def _confusion(exact: int, recall, fp: int) -> list[dict]:
    return [{"scenario": scenario, "exact": exact, "recall": recall, "fp": fp}
            for scenario in fixtures.SCENARIOS]


def test_run3_delta_rows_keep_all_three_runs_and_r2_to_r3_changes():
    run1 = {"confusion": _confusion(31, 0.78, 0)}
    run2 = {"confusion": _confusion(32, 0.86, 0)}
    run3 = _confusion(33, 0.90, 0)
    rows = {row["scenario"]: row for row in m2b_run3.delta_rows(run1, run2, run3)}
    single = rows["single-site"]
    assert single["exact"] == (31, 32, 33)
    assert single["exact_delta_23"] == 1
    assert single["recall"] == (0.78, 0.86, 0.90)
    assert single["recall_delta_23"] == "+0.040"
    assert single["fp"] == (0, 0, 0) and single["fp_delta_23"] == 0


def test_run3_strip_keeps_run1_and_run2_prefix_unchanged():
    prefix = "# Run 1\n\n## Run 2 (post-fix, #43 @ sha)\n\nbody\n"
    appended = prefix + "\n## Run 3 (reported benchmark) — #46 @ sha\n\nnew body\n"
    assert m2b_run3._strip_run3(appended) == prefix
