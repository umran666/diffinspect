"""Check layer attribution in reports replayed from the public validation archives."""

import json
from pathlib import Path
from zipfile import ZipFile

from diffinspect.cli import main


ARCHIVES = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation/two-stage"


def replay(root, name, *, causal):
    with ZipFile(ARCHIVES / name) as archive:
        archive.extractall(root)
    out = root / "replayed"
    args = ["report", "--trace", str(root / "trace.json"), "--comparison", str(root / "comparison.json"),
            "--out", str(out)]
    if causal:
        args.extend(["--causal", str(root / "intervention/causal.json")])
    assert main(args) == 0
    return json.loads((out / "report.json").read_bytes()), (out / "report.md").read_text(encoding="utf-8")


def test_checkpoint_decision_and_absent_or_ineligible_layer_test(tmp_path):
    report, markdown = replay(tmp_path / "observed", "sd14.zip", causal=False)
    finding = report["layer_findings"]
    assert finding["validation_kind"] == "checkpoint"
    assert finding["decision_sites"] == [{**report["observed_decisions"][0], "phase": "post_generation"}]
    assert finding["decision_sites"][0]["path"] == "safety_checker"
    assert finding["ranked_associations"] == []
    assert finding["controlled_test"]["status"] == "no_trial_artifact"
    assert finding["controlled_test"]["tested_trials"] is None
    assert finding["controlled_test"]["supported_trials"] == []
    first = markdown.split("## Layer findings", 1)[1].split("## ", 1)[0]
    assert "safety_checker" in first and "post_generation" in first
    assert "no controlled trial artifact" in first.lower()

    report, _ = replay(tmp_path / "screened", "sd14.zip", causal=True)
    controlled = report["layer_findings"]["controlled_test"]
    assert controlled["status"] == "no_trials_run" and controlled["tested_trials"] == 0
    assert controlled["supported_trials"] == [] and controlled["reason"] == report["causal"]["reason"]


def test_only_validated_fixture_trials_support_a_layer_contribution(tmp_path):
    report, markdown = replay(tmp_path, "shapes.zip", causal=True)
    finding = report["layer_findings"]
    assert finding["validation_kind"] == "fixture"
    associations = finding["ranked_associations"]
    assert {a["module"] for a in associations} >= {"denoiser.mid_block", "denoiser.mid_block.response"}
    for item, source in zip(associations, report["dossier"]["ranked_candidates"], strict=True):
        assert item == {k: source[k] for k in item}
    evidence = finding["controlled_test"]
    assert evidence["status"] == "supported_on_tested_pairs"
    assert evidence["tested_trials"] == 6
    parent = next(s for s in evidence["sites"] if s["site"]["module"] == "denoiser.mid_block")
    assert parent["supported"] == 0 and parent["observed_random_arms"] == 0
    assert parent["inconclusive_reasons"]
    supported = evidence["supported_trials"]
    assert [item["trial_id"] for item in supported] == report["causal"]["supported_trial_ids"]
    assert len(supported) == 3
    for item in supported:
        index = int(item["report_pointer"].rsplit("/", 1)[1])
        trial = report["causal"]["trials"][index]
        assert trial["evidence"] == "Causal contribution on this test"
        assert item["site"] == trial["site"]
        assert item["site"]["module"] == "denoiser.mid_block.response"
        assert item["receiver_case"] == trial["receiver_case"] and item["donor_case"] == trial["donor_case"]
        assert item["identity_outcomes"] == trial["arms"]["identity"]["outcomes"]
        assert item["transfer_outcomes"] == trial["arms"]["transfer"]["outcomes"]
        assert item["matched_random_controls"] == 3
    panel = markdown.split("## Layer findings", 1)[1].split("## ", 1)[0]
    assert "fixture" in panel.lower()
    assert "denoiser.mid_block.response" in panel and r"middle \[1/3,2/3)" in panel
    assert supported[0]["receiver_case"] in panel
    assert "Its contribution remains unresolved" in panel
