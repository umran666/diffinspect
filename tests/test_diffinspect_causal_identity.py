"""Check that a saved trial and each cited random control belong to their scheduled draws."""

from copy import deepcopy
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from diffinspect.cli import main
from diffinspect.records import json_bytes, read_json


VALIDATION = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation"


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
