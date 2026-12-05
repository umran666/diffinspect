"""Regenerate the published 12-trial fixture report through the public CLI."""

import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from diffinspect.cli import main
from diffinspect.dossier import checksum, dossier


ARCHIVE = (Path(__file__).resolve().parents[1] / "examples/diffinspect/validation"
           / "issue-smoke/fixture-confirmation.zip")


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
