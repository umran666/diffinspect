"""Check that a saved trial and each cited random control belong to their scheduled draws."""

from copy import deepcopy
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from diffinspect.cli import main
from diffinspect.records import json_bytes, read_json


VALIDATION = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation"


def test_programmed_fixture_cannot_be_reported_as_an_external_native_experiment(tmp_path, capsys):
    with ZipFile(VALIDATION / "issue-smoke/fixture-confirmation.zip") as source:
        source.extractall(tmp_path)
    path = tmp_path / "arms/causal.json"
    document = read_json(path)
    document["method"]["fixture_dose_design"].update(receipt_source="external", producer="Example lab")
    document["model"]["backend"] = "unet"
    path.write_bytes(json_bytes(document))
    out = tmp_path / "external-report"
    assert main(["report", "--trace", str(tmp_path / "trace.json"), "--comparison", str(tmp_path / "comparison.json"),
                 "--causal", str(path), "--out", str(out)]) == 2
    assert "external" in capsys.readouterr().err.lower()
    assert not (out / "report.json").exists()


@pytest.mark.parametrize("archive,receipt", [
    ("two-stage/shapes.zip", "intervention/causal.json"),
    ("issue-smoke/fixture-confirmation.zip", "arms/causal.json"),
])
def test_archived_control_identity_is_bound_to_trial_and_arm(tmp_path, archive, receipt, capsys):
    with ZipFile(VALIDATION / archive) as source:
        source.extractall(tmp_path)
    path = tmp_path / receipt
    original = read_json(path)
    out = tmp_path / "verified"
    run = ["report", "--trace", str(tmp_path / "trace.json"),
           "--comparison", str(tmp_path / "comparison.json"), "--causal", str(path), "--out", str(out)]
    assert main(run) == 0
    verified = (out / "report.json").read_bytes()
    for edit in ("duplicated arm", "missing arm seed", "different trial ID", "different plan seed"):
        document = deepcopy(original)
        row = next(t for t in document["trials"] if t["trial_id"] == document["supported_trial_ids"][0])
        controls = row["arms"]
        if edit == "duplicated arm":
            assert controls["random-1"]["random_seed"] != controls["random-0"]["random_seed"]
            controls["random-1"] = deepcopy(controls["random-0"])
        elif edit == "missing arm seed":
            del controls["random-0"]["random_seed"]
        elif edit == "different trial ID":
            row["trial_id"] = "f" * 24
            document["supported_trial_ids"][0] = row["trial_id"]
        else:
            document["random_control_seed"] += 1
        path.write_bytes(json_bytes(document))
        assert main(run) == 2, edit
        error = capsys.readouterr().err.lower()
        assert "seed" in error or "trial id" in error
        assert (out / "report.json").read_bytes() == verified

    # A legacy replay could fail after capturing the last random arm's image but
    # before recording its random seed or norm. Such an arm cannot count as matched.
    document = deepcopy(original)
    interrupted_id = document["supported_trial_ids"].pop(0)
    row = next(t for t in document["trials"] if t["trial_id"] == interrupted_id)
    row.update(evidence="Inconclusive", error_type="ValueError", reason="Interrupted random arm")
    row["arms"] = {name: row["arms"][name] for name in ("donor", "identity", "transfer", "random-0")}
    del row["arms"]["random-0"]["random_seed"], row["arms"]["random-0"]["norm_matched"]
    path.write_bytes(json_bytes(document))
    assert main(run) == 0
    regenerated = read_json(out / "report.json")["causal"]
    assert row["trial_id"] not in regenerated["supported_trial_ids"]
    # JSON object keys may be reordered without changing the experiment.
    path.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
    assert main(run) == 0


@pytest.mark.parametrize(("change", "error"), [
    ("missing donor count", "call count"),
    ("zero donor count", "call count"),
    ("boolean donor count", "call count"),
    ("fractional-type receiver count", "call count"),
    ("different positive-dose step", "zero-dose call schedule"),
    ("different positive-dose timestep", "zero-dose call schedule"),
    ("different positive-dose call", "zero-dose call schedule"),
])
def test_published_dose_requires_real_capture_counts_and_the_control_schedule(tmp_path, change, error, capsys):
    with ZipFile(VALIDATION / "issue-smoke/fixture-confirmation.zip") as source:
        source.extractall(tmp_path)
    path = tmp_path / "arms/causal.json"
    document = read_json(path)
    trial = next(t for t in document["trials"] if t["trial_id"] in document["supported_trial_ids"])
    arms = trial["arms"]
    assert arms["donor"]["applied_calls"] == arms["transfer"]["applied_calls"] == 1
    if change == "missing donor count":
        del arms["donor"]["applied_calls"]
    elif change == "zero donor count":
        arms["donor"]["applied_calls"] = 0
    elif change == "boolean donor count":
        arms["donor"]["applied_calls"] = True
    elif change == "fractional-type receiver count":
        arms["identity"]["applied_calls"] = 1.0
    else:
        coordinate = change.split()[-1]
        for arm in arms.values():
            for displacement in arm["displacements"]:
                displacement[coordinate] += 1
    path.write_bytes(json_bytes(document))
    out = tmp_path / "verified"
    assert main(["report", "--trace", str(tmp_path / "trace.json"), "--comparison", str(tmp_path / "comparison.json"),
                 "--causal", str(path), "--out", str(out)]) == 2
    assert error in capsys.readouterr().err.lower()
    assert not (out / "report.json").exists()
