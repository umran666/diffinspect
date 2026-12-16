"""M2b driver tests: input/key separation, plant translation and blind receipt provenance."""

from __future__ import annotations

import gzip
import hashlib
import json

from benchmarks.accuracy import fixtures, heldout, m2b, score
from diffinspect import claims


def _small_counts(monkeypatch, single_site: int = 1) -> None:
    counts = {scenario: 1 for scenario in fixtures.SCENARIOS}
    counts["single-site"] = single_site
    monkeypatch.setattr(heldout, "COUNTS", counts)


def test_score_load_json_reads_plain_and_gzip_json(tmp_path):
    document = {"schema_version": 1, "value": "heldout"}
    plain = tmp_path / "plain.json"
    gz = tmp_path / "plain.json.gz"
    with plain.open("w", encoding="utf-8") as handle:
        json.dump(document, handle)
    with gzip.open(gz, "wt", encoding="utf-8") as handle:
        json.dump(document, handle)
    assert score.load_json(plain) == score.load_json(gz) == document


def test_prepare_writes_input_only_specs_and_separate_plant_key(tmp_path, monkeypatch):
    _small_counts(monkeypatch)
    paths = m2b.prepare("test-only-seed", tmp_path / "work")
    specs = score.load_json(paths["specs"])
    key = score.load_json(paths["answer_key"])
    assert paths["answer_key"].suffix == ".gz"

    assert specs["kind"] == "heldout_inputs_only"
    assert key["kind"] == "heldout_answer_key_plant_only"
    assert specs["master_seed"] == key["master_seed"] == "test-only-seed"
    assert "expected" not in specs["instances"][0]
    assert claims.LOCATED not in json.dumps(specs)
    assert all(row["expected"]["ground_truth_from_plant"] for row in key["instances"])
    assert {row["id"] for row in specs["instances"]} == {row["id"] for row in key["instances"]}
    assert paths["answer_key"] != paths["specs"]
    assert paths["answer_key"].is_file()


def test_plant_translation_respects_effect_band_and_necessary_margin(monkeypatch):
    _small_counts(monkeypatch, single_site=24)
    specs = heldout.generate("test-only-seed")
    singles = [row for row in specs if row["scenario"] == "single-site"]
    general = next(row for row in singles if not row["near_threshold"])
    near = next(row for row in singles if row["near_threshold"])
    necessary = next(row for row in specs if row["scenario"] == "necessary-only"
                     and not row["near_threshold"])

    general_plant = m2b._plant(general)
    near_plant = m2b._plant(near)
    necessary_plant = m2b._plant(necessary)

    assert general_plant["refusing_targets"] == m2b.TARGET_CASES == 30
    assert general_plant["activation"] > fixtures.THRESHOLD
    # The residual stack drifts hidden[0] before the planted module, so the realised margin
    # is close to, but not exactly, the fitted activation target.
    assert abs(near_plant["activation"] - fixtures.THRESHOLD) <= 0.60
    count = len(necessary["modules"])
    margin = necessary_plant["activation"] - fixtures.THRESHOLD
    per_module = necessary_plant["activation"] / count
    assert fixtures.THRESHOLD < necessary_plant["activation"]
    assert 0 < margin < per_module


def test_run_all_produces_blind_receipts_and_report(tmp_path, monkeypatch):
    _small_counts(monkeypatch)
    paths = m2b.prepare("test-only-seed", tmp_path / "work")
    results_dir = tmp_path / "results"
    receipts_path = m2b.run_all(paths["specs"], results_dir)
    assert receipts_path.suffix == ".gz"
    document = score.load_json(receipts_path)
    receipts = document["instances"]

    assert document["instance_count"] == len(fixtures.SCENARIOS) == 8
    assert all("expected" not in row for row in receipts)
    assert all(row["provenance"]["git_head"] for row in receipts)
    assert all(row["provenance"]["inspector_source_sha256"] for row in receipts)
    assert all({"cases.jsonl", "tuned.safetensors", "labels.json"} <= set(row["inputs"])
               for row in receipts)

    key_hash = hashlib.sha256(paths["answer_key"].read_bytes()).hexdigest()
    receipts_hash = hashlib.sha256(receipts_path.read_bytes()).hexdigest()
    assert all(key_hash not in row["inputs"].values() for row in receipts)

    score_path = results_dir / "score.json"
    report_path = tmp_path / "accuracy.md"
    summary = m2b.report(receipts_path, paths["answer_key"], score_path, report_path)
    assert summary["answer_key_gz_sha256"] == key_hash
    assert summary["receipts_gz_sha256"] == receipts_hash
    assert set(summary["criteria"]) == {
        "1_null_decoy_zero_positives", "2_near_threshold_descriptive",
        "3_underpowered_never_positive", "4_uncalibrated_never_causal",
        "5_single_site_recall_precision", "6_distributed_necessary_sufficient_exact",
    }
    report = report_path.read_text(encoding="utf-8")
    assert "Pre-registered criteria 1–6" in report
    assert key_hash in report and receipts_hash in report
    assert score_path.is_file()
