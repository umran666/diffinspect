"""The saved live verdict must agree with independent dose-series validation."""

import json
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

from diffinspect import causal
from diffinspect.cli import main
from diffinspect.records import read_json


def test_live_series_downgrades_only_the_positive_dose_with_a_different_schedule(tmp_path, monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples/diffinspect"
    with ZipFile(examples / "validation/issue-smoke/fixture-confirmation.zip") as archive:
        archive.extractall(tmp_path)
        original = json.loads(archive.read("arms/causal.json"))
    affected = next(t for t in original["trials"] if t["evidence"] == causal.EVIDENCE and t["direction"] == "induction")
    trials = iter(original["trials"])

    def recorded_trial(backend, candidate, pair, *args, direction, strength, **kwargs):
        row = deepcopy(next(trials))
        assert (row["family"], row["direction"], row["configured_strength"]) == (pair[0]["family"], direction, strength)
        if row["trial_id"] == affected["trial_id"]:
            # The individual arms still agree. Only the separate zero-dose run
            # establishes that this positive row used a different call coordinate.
            for arm in row["arms"].values():
                for measurement in arm["displacements"]:
                    measurement["call"] += 1
        return row

    monkeypatch.setattr(causal, "_experiment", recorded_trial)
    monkeypatch.setattr(causal, "_load_recorded", lambda *args: None)
    inputs = ["--trace", str(tmp_path / "trace.json"), "--comparison", str(tmp_path / "comparison.json")]
    arms = tmp_path / "arms"
    assert main(["trace-causal", *inputs, "--top-k", "1", "--max-pairs", "2", "--random-controls", "3",
                 "--fixture-strengths", "0", "0.5", "1", "--fixture-reciprocal",
                 "--replay-prompts", str(examples / "fixtures.jsonl"), "--out", str(arms)]) == 0
    published = read_json(arms / "causal.json")
    row = next(t for t in published["trials"] if t["trial_id"] == affected["trial_id"])
    assert row["evidence"] == causal.UNKNOWN
    assert "zero-dose" in row["reason"]
    assert len(published["trials"]) == len(original["trials"])
    assert published["supported_trial_ids"] == [i for i in original["supported_trial_ids"] if i != affected["trial_id"]]
    for saved, baseline in zip(published["trials"], original["trials"]):
        if saved["trial_id"] != affected["trial_id"]:
            assert (saved["trial_id"], saved["evidence"], saved["reason"]) == (
                baseline["trial_id"], baseline["evidence"], baseline["reason"]
            )
    assert main(["report", *inputs, "--causal", str(arms / "causal.json"), "--out", str(tmp_path / "checked")]) == 0
