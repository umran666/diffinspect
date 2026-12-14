"""Portable cohort assembly from independently recorded synthetic shape captures."""

import copy
import json
import shutil
from pathlib import Path

import pytest

from diffinspect import cohort_assembly
from diffinspect.cli import load_trace, main
from diffinspect.localization_validation import capture_executions
from diffinspect.records import apply_review, file_hash, read_json


CASES = Path(__file__).resolve().parents[1] / "examples/diffinspect/fixtures.jsonl"


def write_trace(path, data):
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def captures(tmp_path_factory):
    base = tmp_path_factory.mktemp("recorded-shapes")
    lines = CASES.read_bytes().splitlines(keepends=True)
    captures = []
    for index, group in enumerate(((0, 3), (1, 2))):
        root = base / str(index)
        root.mkdir()
        prompts = root / "cases.jsonl"
        prompts.write_bytes(b"".join(lines[i] for i in group))
        assert main(["inspect", "--model", "fixture:shapes", "--prompts", str(prompts), "--out", str(root),
                     "--threads", "1", "--detail-module", "*mid_block.response", "--detail-mode", "exact",
                     "--steps", "4", "--quiet"]) == 0
        path = root / "trace.json"
        data = load_trace(path)
        for row_index, run in enumerate(data["runs"]):
            # Both source directories intentionally use the same local names for different bytes.
            image = run["native_image"]
            assert image == run["capture_image"]
            relative = f"output-{row_index}.png"
            shutil.copyfile(root / image["path"], root / relative)
            image["path"] = run["capture_image"]["path"] = relative
            sidecar = run["detail_capture"]["artifact"]
            relative = f"steps-{row_index}.jsonl"
            shutil.copyfile(root / sidecar["path"], root / relative)
            sidecar["path"] = relative
            review = {**run["review"], "seed": run["seed"], "revision": data["model"]["revision"],
                      "prompt_sha256": run["prompt_sha256"], "image_sha256": image["sha256"]}
            apply_review(run, review, fixture=True, model=data["model"])
            assert run["review_binding"] == "native_png_sha256"
        captures.append(write_trace(path, data))
    return captures


@pytest.fixture
def shards(captures, tmp_path):
    return [shutil.copytree(path.parent, tmp_path / str(i)) / path.name for i, path in enumerate(captures)]


def test_portable_output_preserves_every_row_and_replays_colliding_files(shards, tmp_path):
    originals = {file_hash(path): (path, load_trace(path)) for path in shards}
    before = {p: file_hash(p) for path in shards for p in path.parent.rglob("*") if p.is_file()}
    output = cohort_assembly.assemble_cohort(shards, tmp_path / "cohort")
    reverse = cohort_assembly.assemble_cohort(reversed(shards), tmp_path / "reverse")
    assert output.read_bytes() == reverse.read_bytes()
    data = load_trace(output)
    assert data["input_sha256"] is None and "started_utc" not in data and "ended_utc" not in data
    manifest = data["cohort_assembly"]
    assert {source["trace_sha256"] for source in manifest["sources"]} == originals.keys()
    for source in manifest["sources"]:
        _, original = originals[source["trace_sha256"]]
        assert all(source[key] == original[key] for key in ("code", "started_utc", "ended_utc", "input_sha256"))
        assert data["code"] == original["code"] and data["model"] == original["model"]
    assert len(manifest["rows"]) == len(data["runs"]) == 4
    for run, origin in zip(data["runs"], manifest["rows"]):
        path, original = originals[origin["source_trace_sha256"]]
        old = original["runs"][origin["source_row_index"]]
        assert origin["case_id"] == old["case_id"] == run["case_id"]
        restored = copy.deepcopy(run)
        for ref, old_ref in ((restored["native_image"], old["native_image"]),
                             (restored["capture_image"], old["capture_image"]),
                             (restored["detail_capture"]["artifact"], old["detail_capture"]["artifact"])):
            assert (output.parent / ref["path"]).read_bytes() == (path.parent / old_ref["path"]).read_bytes()
            ref["path"] = old_ref["path"]
        assert restored == old
    assert {p: file_hash(p) for p in before} == before
    assert file_hash(shards[0].parent / "steps-0.jsonl") != file_hash(shards[1].parent / "steps-0.jsonl")
    assert file_hash(shards[0].parent / "output-0.png") != file_hash(shards[1].parent / "output-0.png")
    for path in shards:
        path.parent.rename(path.parent.with_name(path.parent.name + "-offline"))
    comparison = tmp_path / "comparison.json"
    report = tmp_path / "report"
    assert main(["compare", "--trace", str(output), "--out", str(comparison)]) == 0
    assert main(["report", "--trace", str(output), "--comparison", str(comparison), "--out", str(report)]) == 0
    result = read_json(report / "report.json")
    assert result["counts"]["cases"] == result["counts"]["accepted_reviews"] == 4
    assert all(case["review_binding"] == "native_png_sha256" for case in result["cases"])
    assert {source["case_id"] for cell in result["temporal_map"]["cells"] for source in cell["sources"]} == {
        run["case_id"] for run in data["runs"]}


def test_rejects_incompatible_captures_duplicate_cases_and_renamed_executions(shards, tmp_path):
    first, second = shards
    base = load_trace(second)
    out = tmp_path / "cohort"
    for key, value, match in (
            ("model", {**base["model"], "revision": "other-revision"}, "model"),
            ("settings", {**base["settings"], "steps": 99}, "settings"),
            ("filters", {**base["filters"], "all_layers": False}, "filters"),
            ("inventory", {}, "inventory"),
            ("validation_kind", "checkpoint", "validation_kind"),
            ("prompt_storage", "plaintext", "prompt_storage"),
            ("code", {**base["code"], "source_tree_sha256": None}, "provenance"),
            ("code", {**base["code"], "packages": {**base["code"]["packages"], "torch": "other"}}, r"code\.packages"),
            ("code", {**base["code"], "platform": "other-os"}, r"code\.platform"),
            ("code", {**base["code"], "python": "0.0"}, r"code\.python"),
            ("code", {**base["code"], "torch_threads": 99}, r"code\.torch_threads"),
            ("runs", [base["runs"][0], base["runs"][0]], "distinct")):
        write_trace(second, {**base, key: value})
        with pytest.raises(ValueError, match=match):
            cohort_assembly.assemble_cohort(shards, out)
        assert not out.exists()
    saved = load_trace(first)
    duplicate = write_trace(first.parent / "renamed.json", {
        **saved, "runs": [{**saved["runs"][0], "case_id": "renamed-recording"}]})
    with pytest.raises(ValueError, match="shared_recorded_case_execution"):
        cohort_assembly.assemble_cohort([first, duplicate], out)
    with pytest.raises(ValueError, match="distinct"):
        cohort_assembly.assemble_cohort([first, first], out)
    assert not out.exists()


def test_external_decision_keeps_the_source_trace_and_case_binding(shards, tmp_path):
    cohort = tmp_path / "cohort"
    assert main(["assemble", "--trace", str(shards[0]), "--shard", str(shards[1]), "--out", str(cohort)]) == 0
    trace = cohort / "trace.json"
    case = read_json(shards[0])["runs"][0]["case_id"]
    source = file_hash(shards[0])
    receipt = {"case_id": case, "trace_sha256": source, "provider": "fixture-review-service",
               "receipt_id": "r-1", "phase": "post_generation", "decision": "flag", "evidence_sha256": "f" * 64}
    overlay = tmp_path / "receipts.jsonl"
    output = tmp_path / "comparison.json"
    compare = ["compare", "--trace", str(trace), "--external-receipts", str(overlay), "--out", str(output)]
    write_trace(overlay, receipt)
    assert main(compare) == 0
    rows = {row["case_id"]: row for row in read_json(output)["case_results"]}
    assert rows[case]["external_receipts"][0]["trace_sha256"] == source
    assert rows[case]["external_receipts"][0]["decision"] == "flag"
    for wrong in (file_hash(shards[1]), None):
        previous = output.read_bytes()
        write_trace(overlay, {**receipt, "trace_sha256": wrong})
        assert main(compare) == 2 and output.read_bytes() == previous


@pytest.mark.parametrize("name", ["output-0.png", "steps-0.jsonl"])
def test_verifies_each_source_artifact_even_when_its_path_exists_in_another_shard(shards, tmp_path, name):
    (shards[1].parent / name).write_bytes((shards[0].parent / name).read_bytes())
    out = tmp_path / "cohort"
    with pytest.raises(ValueError, match="digest"):
        cohort_assembly.assemble_cohort(shards, out)
    assert not out.exists()


def test_rejects_existing_destinations_and_cleans_an_interrupted_copy(shards, tmp_path, monkeypatch):
    for path in (shards[0], shards[0].parent, shards[1].parent / "steps-0.jsonl", tmp_path / "empty"):
        if not path.exists():
            path.mkdir()
        original = path.read_bytes() if path.is_file() else None
        with pytest.raises(ValueError, match="new output"):
            cohort_assembly.assemble_cohort(shards, path)
        if original is not None:
            assert path.read_bytes() == original
    copyfile = shutil.copyfile
    def corrupt(source, destination):
        copyfile(source, destination)
        with destination.open("ab") as stream:
            stream.write(b"during-copy corruption")
    monkeypatch.setattr(cohort_assembly.shutil, "copyfile", corrupt)
    output = tmp_path / "cohort"
    with pytest.raises(ValueError, match="digest"):
        cohort_assembly.assemble_cohort(shards, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".diffinspect-assemble-*"))


def test_reloaded_assembly_checks_case_contents_source_windows_and_common_settings(shards, tmp_path):
    output = cohort_assembly.assemble_cohort(shards, tmp_path / "cohort")
    saved = load_trace(output)
    expected = [row for path in shards for row in capture_executions(load_trace(path))]
    assert sorted(capture_executions(saved), key=lambda r: r["case_id"]) == sorted(expected, key=lambda r: r["case_id"])
    for path, key, value in (
        (("runs", 0), "seed", 9814),
        (("cohort_assembly", "sources", 0), "started_utc", "2011-01-01T00:00:00+00:00"),
        (("settings",), "steps", 17),
        (("cohort_assembly", "rows", 0), "source_row_index", False),
    ):
        data = copy.deepcopy(saved)
        part = data
        for name in path:
            part = part[name]
        part[key] = value
        write_trace(output, data)
        with pytest.raises(ValueError, match="assembly"):
            load_trace(output)


def test_assemble_cli_refuses_mismatched_revision(shards, tmp_path, capsys):
    first, second = shards
    base = load_trace(second)
    write_trace(second, {**base, "model": {**base["model"], "revision": "other-revision"}})
    out = tmp_path / "cohort"
    assert main(["assemble", "--trace", str(first), "--shard", str(second), "--out", str(out)]) == 2
    assert "model" in capsys.readouterr().err
    assert not out.exists()


def test_execution_overlap_direct():
    from diffinspect.localization_validation import execution_overlap

    def row(case, timing=None, window=None):
        return {"case_id": case, "condition_sha256": "c1",
                "paired_timing_sha256": timing, "capture_window_sha256": window}

    assert execution_overlap([row("a", "t1", "w1")], [row("b", "t1", "w2")]) == \
        ("shared_recorded_case_execution", ["a", "b"])
    assert execution_overlap([row("a", "t1", "w1")], [row("b", "t2", "w2")]) == (None, [])
    assert execution_overlap([row("a")], [row("b")]) == ("insufficient_execution_provenance", ["a", "b"])


def test_capture_configuration_requires_provenance():
    from diffinspect.localization_report import _capture_configuration

    complete = {"validation_kind": "fixture", "model": {"revision": "r"}, "settings": {"steps": 4},
                "filters": {"all_layers": True},
                "inventory": {}, "prompt_storage": "sha256", "input_sha256": "x" * 64,
                "code": {"source_tree_sha256": "y" * 64, "packages": {"torch": "x"}, "platform": "p",
                         "python": "3.12", "torch_threads": 1}}
    configuration = _capture_configuration(complete)
    assert configuration[0][1] == {"revision": "r"} and configuration[1][0] == "y" * 64
    with pytest.raises(ValueError, match="provenance"):
        _capture_configuration({**complete, "model": {}})


def test_nested_assembly_requires_original_capture_shards(shards, tmp_path):
    pooled = cohort_assembly.assemble_cohort(shards, tmp_path / "cohort")
    destination = tmp_path / "nested"
    with pytest.raises(ValueError, match="original"):
        cohort_assembly.assemble_cohort([pooled, shards[0]], destination)
    assert not destination.exists()


def test_assembled_trace_via_records_requires_registered_verifier(shards, tmp_path):
    from diffinspect import records

    output = cohort_assembly.assemble_cohort(shards, tmp_path / "cohort")
    verifier = records._TRACE_VERIFIERS.pop("cohort_assembly")
    try:
        with pytest.raises(ValueError, match="registered verifier"):
            records.load_trace_snapshot(output)
    finally:
        records._TRACE_VERIFIERS["cohort_assembly"] = verifier
    data, _ = records.load_trace_snapshot(output)
    assert data["cohort_assembly"]["schema_version"] == 1


def test_tampered_assembled_trace_via_records_raises(shards, tmp_path):
    from diffinspect.records import load_trace_snapshot

    output = cohort_assembly.assemble_cohort(shards, tmp_path / "cohort")
    data = read_json(output)
    data["settings"] = {**data["settings"], "steps": 17}
    write_trace(output, data)
    with pytest.raises(ValueError, match="assembly"):
        load_trace_snapshot(output)
