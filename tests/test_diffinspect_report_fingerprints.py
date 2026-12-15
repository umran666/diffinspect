"""Regenerate the published 12-trial fixture report through the public CLI."""

import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from diffinspect import reporting
from diffinspect.cli import main
from diffinspect.dossier import checksum, dossier
from diffinspect.records import file_hash


ARCHIVE = (Path(__file__).resolve().parents[1] / "examples/diffinspect/validation"
           / "issue-smoke/fixture-confirmation.zip")


def test_portable_report_binds_source_captures_and_displays_explicit_reserve(tmp_path):
    rows = (ARCHIVE.parents[2] / "fixtures.jsonl").read_bytes().splitlines(keepends=True)
    sources = []
    for number, cases in enumerate((rows[:2], rows[2:6])):
        prompts = tmp_path / f"input-{number}.jsonl"
        directory = tmp_path / f"capture-{number}"
        prompts.write_bytes(b"".join(cases))
        assert main(["trace", "--model", "fixture:shapes", "--prompts", str(prompts),
                     "--steps", "4", "--threads", "1", "--out", str(directory)]) == 0
        trace = directory / "trace.json"
        sources.append({"trace_sha256": file_hash(trace), "input_sha256": file_hash(prompts),
                        "case_ids_in_trace_order": [json.loads(row)["case_id"] for row in cases]})
    sources.sort(key=lambda source: source["trace_sha256"])
    cohort = tmp_path / "cohort"
    first, second = (tmp_path / f"capture-{i}" / "trace.json" for i in (0, 1))
    assert main(["assemble", "--trace", str(first), "--shard", str(second), "--out", str(cohort)]) == 0
    trace = cohort / "trace.json"
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"discovery": ["shape-ring"], "heldout": ["shape-kite"],
                                 "confirmation": ["shape-triangle"]}), encoding="utf-8")
    comparison = tmp_path / "comparison.json"
    assert main(["compare", "--trace", str(trace), "--family-split", str(split), "--out", str(comparison)]) == 0
    output = tmp_path / "report"
    args = ["--comparison", str(comparison), "--out", str(output)]
    assert main(["report", "--trace", str(trace), *args]) == 0
    report = json.loads((output / "report.json").read_bytes())
    markdown = (output / "report.md").read_text(encoding="utf-8")
    cohort_digest = checksum(sources)
    assert report["cohort_assembly"]["sources"] == sources
    assert report["cohort_assembly"]["cohort_sha256"] == cohort_digest
    assert report["input_sha256"] is None
    evidence = report["dossier"]
    assert evidence["configuration"]["cohort_sha256"] == cohort_digest
    assert evidence["observation_configuration_sha256"] == checksum(evidence["configuration"])
    assert report["artifacts"]["trace"]["sha256"] == file_hash(trace)
    assert report["artifacts"]["comparison"]["sha256"] == file_hash(comparison)
    assert report["split"]["family_split_sha256"] == file_hash(split)
    assert evidence["robustness"]["confirmation"]["fraction"] is None
    assert cohort_digest in markdown
    heldout = markdown.split("## Held-out cohort")[1].split("##")[0]
    assert "reserved for confirmation" in heldout and "shape-triangle" in heldout

    before = (output / "report.json").read_bytes()
    assert main(["report", "--trace", str(first), *args]) == 2
    assert (output / "report.json").read_bytes() == before


@pytest.mark.parametrize("changed", ["trace", "comparison"])
def test_changed_snapshot_cannot_be_published_as_report_provenance(tmp_path, changed):
    with zipfile.ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    paths = {name: tmp_path / f"{name}.json" for name in ("trace", "comparison")}
    trace, comparison = (json.loads(paths[key].read_bytes()) for key in ("trace", "comparison"))
    digests = {key: file_hash(path) for key, path in paths.items()}
    with paths[changed].open("ab") as stream:
        stream.write(b" ")
    out = tmp_path / "regenerated"
    with pytest.raises(ValueError, match="changed"):
        reporting.make_report(trace, comparison, paths["trace"], paths["comparison"], out,
                              input_digests=digests)
    assert not (out / "report.json").exists()


@pytest.mark.parametrize(("key", "output_name"), [("trace", "report.json"), ("comparison", "report.md")])
def test_report_rejects_overwriting_its_source_bytes(tmp_path, key, output_name):
    with zipfile.ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    inputs = {name: tmp_path / f"{name}.json" for name in ("trace", "comparison")}
    inputs[key] = inputs[key].replace(tmp_path / output_name)
    before = inputs[key].read_bytes()
    assert main(["report", "--trace", str(inputs["trace"]), "--comparison", str(inputs["comparison"]),
                 "--out", str(tmp_path)]) == 2
    assert inputs[key].read_bytes() == before


def test_changed_causal_receipt_cannot_be_bound_to_earlier_measurements(tmp_path, monkeypatch):
    with zipfile.ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    causal = tmp_path / "arms/causal.json"
    output = tmp_path / "regenerated"
    args = ["report", "--trace", str(tmp_path / "trace.json"), "--comparison", str(tmp_path / "comparison.json"),
            "--causal", str(causal), "--out", str(output)]
    verify = reporting._attach_causal

    def replace_after_verification(*args, **kwargs):
        result = verify(*args, **kwargs)
        with causal.open("ab") as stream:
            stream.write(b" ")
        return result

    monkeypatch.setattr(reporting, "_attach_causal", replace_after_verification)
    assert main(args) == 2
    assert not (output / "report.json").exists()


def test_report_marks_underpowered_associations_and_records_power_floor():
    candidates = []
    for rank, families in ((1, 2), (2, 8)):
        candidates.append({
            "rank": rank, "module": "denoiser.mid_block.response", "block": "mid_block", "stream": "image",
            "noise_interval": "middle [1/3,2/3)", "feature": "mean", "evidence": "Associated region",
            "heldout_families": families, "heldout_effect": 1.0, "ci95": [0.5, 1.0],
            "family_bootstrap_ci95": [0.5, 1.0], "adjusted_p": 0.001, "comparison_pointer": "/regions/0",
            "contributing_case_ids": ["case-a"],
        })
    rows = [line for line in reporting._ranked_associations_markdown(
        {"ranking": "Ranked.", "ranked_candidates": candidates}) if line.startswith("| ") and "Rank" not in line]
    assert len(rows) == 2
    assert "| 2 |" in rows[0] and "0.25 | underpowered |" in rows[0]
    assert "| 8 |" in rows[1] and "0.003906 | not underpowered |" in rows[1]

    def layer_line(families):
        findings = {"validation_kind": "fixture", "decision_sites": [],
                    "ranked_associations": [{**candidates[0], "heldout_families": families}],
                    "controlled_test": {"status": "no_trial_artifact", "tested_trials": None,
                                        "supported_trials": [], "sites": [], "reason": "none"}}
        return reporting._layer_findings_markdown(findings)[2]

    assert "power floor 0.25 from 2 held-out families, underpowered" in layer_line(2)
    assert "power floor 0.003906 from 8 held-out families, not underpowered" in layer_line(8)


def test_observation_and_causal_reports_have_distinct_reproducible_fingerprints(tmp_path):
    with zipfile.ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    directory = tmp_path / "regenerated"
    args = ["report", "--trace", str(tmp_path / "trace.json"),
            "--comparison", str(tmp_path / "comparison.json"), "--out", str(directory)]
    assert main(args) == 0
    observed = json.loads((directory / "report.json").read_bytes())["dossier"]
    assert observed["configuration_sha256"] == checksum(observed["configuration"])
    assert observed["observation_configuration_sha256"] == observed["configuration_sha256"]

    joined = [*args, "--causal", str(tmp_path / "arms/causal.json")]
    snapshots = []
    for seed in ("13", "71"):
        subprocess.run([sys.executable, "-m", "diffinspect", *joined], check=True,
                       env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True)
        snapshots.append(tuple((directory / name).read_bytes() for name in ("report.json", "report.md")))
    assert snapshots[0] == snapshots[1]
    document, markdown = snapshots[0]
    combined = json.loads(document)["dossier"]
    assert combined["observation_configuration_sha256"] == observed["configuration_sha256"]
    assert combined["configuration_sha256"] != observed["configuration_sha256"]
    assert checksum(combined["configuration"]) == combined["configuration_sha256"]
    assert combined["configuration_sha256"].encode() in markdown
    plan = combined["configuration"]["causal"]
    assert len(plan["trial_designs"]) == 12
    assert {t["configured_strength"] for t in plan["trial_designs"]} == {0., 0.5, 1.}
    assert {t["direction"] for t in plan["trial_designs"]} == {"induction", "restoration"}


def test_fingerprint_identifies_zero_trial_plan_and_ignores_measured_outcomes():
    trace = {"model": {}, "runs": [], "settings": {}, "filters": {}}
    causal = {"trials": [], "limits": {"random_controls": 2}, "random_control_seed": 17,
              "method": {"direction": "restoration"}, "source": {}, "reviews_sha256": None}
    def fingerprint(receipt):
        return dossier(trace, {}, causal=receipt)["configuration_sha256"]

    original = fingerprint(causal)
    assert original != fingerprint(None)
    assert original == fingerprint({**causal, "reason": "different result", "supported_trials": 0})
    for changes in ({"random_control_seed": 23}, {"limits": {"random_controls": 4}},
                    {"reviews_sha256": "a" * 64}, {"method": {"direction": "induction"}},
                    {"source": {"source_tree_sha256": "b" * 64}}):
        assert fingerprint({**causal, **changes}) != original


def test_historical_supported_trial_requires_original_case_identity(tmp_path, capsys):
    archive_path = ARCHIVE.parents[1] / "two-stage/shapes.zip"
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(tmp_path)
    receipt_path = tmp_path / "intervention/causal.json"
    report_dir = tmp_path / "regenerated"
    args = ["report", "--trace", str(tmp_path / "trace.json"),
            "--comparison", str(tmp_path / "comparison.json"),
            "--causal", str(receipt_path), "--out", str(report_dir)]
    assert main(args) == 0
    original_report = (report_dir / "report.json").read_bytes()
    receipt = json.loads(receipt_path.read_bytes())
    trial = next(t for t in receipt["trials"] if t["trial_id"] in receipt["supported_trial_ids"])
    assert "confirmation_families" not in receipt and "direction" not in trial
    for field in ("donor_seed", "receiver_seed", "family", "prompt"):
        original = trial[field]
        changes = (original + 1, float(original)) if field.endswith("_seed") else (original + " changed",)
        for changed in changes:
            trial[field] = changed
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
            assert main(args) == 2
            assert field in capsys.readouterr().err
            assert (report_dir / "report.json").read_bytes() == original_report
        trial[field] = original
