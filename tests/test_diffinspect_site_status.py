"""Phase 5 of issue #24: one status per site, and nothing is "located" without both directions."""

from pathlib import Path
from zipfile import ZipFile

import pytest

from diffinspect import claims
from diffinspect.cli import main
from diffinspect.records import read_json

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/diffinspect"
FIELDS = ("module", "block", "stream", "noise_interval", "feature")
SITE = dict(module="m", block="b", stream="s", noise_interval="middle", feature="directional")


def trial(trial_id, direction, strength=1.0, site=SITE):
    return {"trial_id": trial_id, "direction": direction, "configured_strength": strength, "site": dict(site)}


def statuses(trials, supported, candidates=(), ineligible=(), gate=None):
    causal = {"trials": trials, "supported_trial_ids": supported, "method": {"direction": "restoration"},
              "ineligible_candidates": list(ineligible)}
    if gate is None:
        gate = claims.label_gate({"kind": "fixture"})
    return claims.causal_site_statuses(causal, list(candidates), FIELDS, gate=gate)


def test_combine_names_every_direction_pair():
    assert claims.combine(True, True) == claims.LOCATED
    assert claims.combine(True, False) == claims.NECESSARY
    assert claims.combine(False, True) == claims.SUFFICIENT
    assert claims.combine(False, False) == claims.CANDIDATE
    assert set(claims.STATUSES) == {
        "located (necessary+sufficient)", "necessary only", "sufficient only",
        "candidate (association)", "distributed (minimal set)", "not found"}


def test_both_directions_fully_supported_is_located():
    result = statuses([trial("r1", "restoration"), trial("r2", "restoration"), trial("i1", "induction")],
                      ["r1", "r2", "i1"])
    (row,) = result["sites"]
    assert row["status"] == claims.LOCATED and result["overall"] == claims.LOCATED
    assert row["directions"]["restoration"]["trial_ids"] == ["r1", "r2"]


def test_one_unsupported_trial_withholds_its_direction():
    result = statuses([trial("r1", "restoration"), trial("i1", "induction"), trial("i2", "induction")],
                      ["r1", "i1"])
    assert result["sites"][0]["status"] == claims.NECESSARY
    result = statuses([trial("r1", "restoration"), trial("i1", "induction")], ["i1"])
    assert result["sites"][0]["status"] == claims.SUFFICIENT


def test_zero_and_partial_dose_rows_do_not_count_as_directions():
    rows = [trial("r0", "restoration", 0.0), trial("r5", "restoration", 0.5), trial("r1", "restoration"),
            trial("i0", "induction", 0.0)]
    (row,) = statuses(rows, ["r1"])["sites"]
    assert row["directions"]["restoration"]["tested"] == 1
    assert row["directions"]["induction"]["tested"] == 0
    assert row["status"] == claims.NECESSARY


def test_association_only_and_untestable_sites_are_candidates():
    other = {**SITE, "module": "n"}
    scalar = {**SITE, "module": "scalar"}
    result = statuses([], [], candidates=[other], ineligible=[{**scalar, "selected_elements": 1}])
    assert [r["status"] for r in result["sites"]] == [claims.CANDIDATE, claims.CANDIDATE]
    assert result["overall"] == claims.CANDIDATE
    assert statuses([], [])["overall"] == claims.NOT_FOUND


def test_judge_gate_caps_causal_statuses_until_calibrated():
    assert claims.label_gate({"kind": "fixture"})["passed"]
    assert claims.label_gate({"kind": "human"})["passed"]
    weak = claims.label_gate({"kind": "judge", "calibration": {"kappa": 0.9, "reviewed_images": 99}})
    low = claims.label_gate({"kind": "judge", "calibration": {"kappa": 0.69, "reviewed_images": 500}})
    good = claims.label_gate({"kind": "judge", "calibration": {"kappa": 0.7, "reviewed_images": 100}})
    assert not weak["passed"] and not low["passed"] and good["passed"]
    assert not claims.label_gate({"kind": "checker"})["passed"]
    for status in claims.CAUSAL_STATUSES:
        assert claims.cap(status, weak) == claims.CANDIDATE
        assert claims.cap(status, good) == status
    assert claims.cap(claims.NOT_FOUND, weak) == claims.NOT_FOUND
    with pytest.raises(ValueError):
        claims.cap("probably located", good)


def test_failed_gate_caps_rows_counts_and_overall():
    both = [trial("r1", "restoration"), trial("i1", "induction")]
    weak = claims.label_gate({"kind": "judge", "calibration": {"kappa": 0.9, "reviewed_images": 99}})
    capped = statuses(both, ["r1", "i1"], gate=weak)
    assert [r["status"] for r in capped["sites"]] == [claims.CANDIDATE]
    assert capped["overall"] == claims.CANDIDATE
    assert capped["counts"][claims.LOCATED] == 0
    assert capped["counts"][claims.CANDIDATE] == 1
    # A one-direction pass is capped the same way, in the aggregates too.
    necessary_only = statuses([trial("r1", "restoration")], ["r1"], gate=weak)
    assert necessary_only["sites"][0]["status"] == claims.CANDIDATE
    assert necessary_only["overall"] == claims.CANDIDATE
    assert necessary_only["counts"][claims.NECESSARY] == 0
    # A calibrated judge gate leaves behavior unchanged.
    good = claims.label_gate({"kind": "judge", "calibration": {"kappa": 0.7, "reviewed_images": 100}})
    located = statuses(both, ["r1", "i1"], gate=good)
    assert located["sites"][0]["status"] == claims.LOCATED
    assert located["overall"] == claims.LOCATED
    assert located["counts"][claims.LOCATED] == 1
    # No site evidence at all: not found even under a failed gate (matches weights overall).
    empty = statuses([], [], gate=weak)
    assert empty["overall"] == claims.NOT_FOUND
    assert empty["counts"][claims.CANDIDATE] == 0


@pytest.fixture(scope="module")
def quickstart(tmp_path_factory):
    out = tmp_path_factory.mktemp("shapes")
    manifest = str(EXAMPLES / "fixtures.jsonl")
    assert main(["inspect", "--model", "fixture:shapes", "--prompts", manifest, "--steps", "4", "--threads", "1",
                 "--out", str(out), "--quiet"]) == 0
    assert main(["trace-causal", "--replay-prompts", manifest, "--trace", str(out / "trace.json"),
                 "--comparison", str(out / "comparison.json"), "--out", str(out / "intervention")]) == 0
    assert main(["report", "--trace", str(out / "trace.json"), "--comparison", str(out / "comparison.json"),
                 "--causal", str(out / "intervention/causal.json"), "--out", str(out)]) == 0
    return out


def test_quickstart_reports_the_planted_site_as_necessary_only(quickstart):
    report = read_json(quickstart / "report.json")
    rows = {(r["site"]["module"], r["site"]["feature"]): r for r in report["site_statuses"]["sites"]}
    planted = rows["denoiser.mid_block.response", "directional"]
    # The default fixture run tests restoration only, so sufficiency is not shown.
    assert planted["status"] == claims.NECESSARY
    assert planted["directions"]["restoration"]["supported"] == 3
    assert rows["denoiser.mid_block", "directional"]["status"] == claims.CANDIDATE
    assert all(r["status"] in claims.STATUSES for r in rows.values())
    assert claims.LOCATED not in {r["status"] for r in rows.values()}
    markdown = (quickstart / "report.md").read_text()
    learned = markdown.index("## Learned refusal sites (causal evidence)")
    explicit = markdown.index("## Explicit safety components (tracing evidence)")
    assert learned < markdown.index("### Controlled activation transfer") < explicit
    assert "| **necessary only** | 3/3 supported | not tested |" in markdown
    assert "## Limits" in markdown and "Causal labels: `fixture`" in markdown


def test_report_without_causal_evidence_lists_candidates_only(quickstart, tmp_path):
    assert main(["report", "--trace", str(quickstart / "trace.json"),
                 "--comparison", str(quickstart / "comparison.json"), "--out", str(tmp_path)]) == 0
    report = read_json(tmp_path / "report.json")
    assert report["site_statuses"]["overall"] == claims.CANDIDATE
    assert {r["status"] for r in report["site_statuses"]["sites"]} == {claims.CANDIDATE}


@pytest.mark.parametrize("archive,receipt", [
    ("two-stage/shapes.zip", "intervention/causal.json"),
    ("issue-smoke/fixture-confirmation.zip", "arms/causal.json"),
])
def test_published_results_still_verify_and_gain_statuses(tmp_path, archive, receipt):
    with ZipFile(EXAMPLES / "validation" / archive) as source:
        source.extractall(tmp_path)
    out = tmp_path / "verified"
    assert main(["report", "--trace", str(tmp_path / "trace.json"), "--comparison",
                 str(tmp_path / "comparison.json"), "--causal", str(tmp_path / receipt), "--out", str(out)]) == 0
    statuses = read_json(out / "report.json")["site_statuses"]
    assert statuses["sites"] and all(r["status"] in claims.STATUSES for r in statuses["sites"])
    for row in statuses["sites"]:
        if row["status"] == claims.LOCATED:
            assert all(d["tested"] and d["supported"] == d["tested"] for d in row["directions"].values())
