"""Unit tests for the Run 2 report append/delta helpers."""

from __future__ import annotations

from benchmarks.accuracy import fixtures, m2b_run2


def _confusion(exact: int, recall, fp: int) -> list[dict]:
    return [{"scenario": scenario, "exact": exact, "recall": recall, "fp": fp}
            for scenario in fixtures.SCENARIOS]


def test_delta_rows_reports_exact_recall_and_fp_changes():
    run1 = {"confusion": _confusion(31, 0.78, 0)}
    run2 = _confusion(32, 0.86, 0)
    rows = {row["scenario"]: row for row in m2b_run2.delta_rows(run1, run2)}
    single = rows["single-site"]
    assert single["exact_before"] == 31 and single["exact_after"] == 32
    assert single["exact_delta"] == 1
    assert single["recall_delta"] == "+0.080"
    assert single["fp_before"] == single["fp_after"] == 0
    assert single["fp_delta"] == 0


def test_delta_rows_handles_null_recall():
    run1 = {"confusion": _confusion(300, None, 0)}
    run2 = _confusion(300, None, 0)
    rows = {row["scenario"]: row for row in m2b_run2.delta_rows(run1, run2)}
    assert rows["null"]["recall_delta"] == "n/a"


def test_strip_run2_keeps_run1_prefix_unchanged():
    run1 = "# Run 1\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"
    appended = run1 + "\n## Run 2 (post-fix, #43 @ sha) — instances already seen in Run 1\n\nbody\n"
    assert m2b_run2._strip_run2(appended) == run1
