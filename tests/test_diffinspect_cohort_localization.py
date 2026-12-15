"""Pooling storage batches must preserve the single-trace statistical experiment."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from diffinspect import localization_report
from diffinspect.cli import main
from diffinspect.localization_validation import capture_executions, execution_overlap
from diffinspect.records import file_hash


ARCHIVE = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation/0.5.0/fixture-replay.zip"


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_shard_pool_preserves_frozen_family_split_measurements_and_sidecars(tmp_path):
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_bytes())
    runs = trace["runs"]
    families = sorted({r["family"] for r in runs})
    assignment = {"discovery": families[::2], "heldout": families[1::2]}
    split = write(tmp_path / "split.json", assignment)
    a = write(tmp_path / "a.json", {**trace, "runs": runs[::2]})
    b = write(tmp_path / "b.json", {**trace, "runs": runs[1::2]})
    common = ["localize", "--family-split", str(split)]
    output = tmp_path / "result.json"

    def run(*args):
        return main([*common, *map(str, args), "--out", str(output)])

    assert run("--trace", tmp_path / "trace.json") == 0
    whole = json.loads(output.read_bytes())
    assert run("--trace", a, "--shard", b, "--replicate", a) == 0
    pooled = json.loads(output.read_bytes())
    assert pooled["ranking"]["split"] == {**assignment, "seed": None, "source": "explicit_assignment"}
    assert pooled["summary"] == whole["summary"]
    assert pooled["labels"] == whole["labels"]
    assert pooled["ranking"]["sites"] == whole["ranking"]["sites"]
    assert sorted(pooled["ranking"]["detail_coverage"], key=lambda row: row["case_id"]) == sorted(
        whole["ranking"]["detail_coverage"], key=lambda row: row["case_id"])
    assert pooled["validation"]["baseline_comparison"] == whole["validation"]["baseline_comparison"]
    assert pooled["validation"]["replications"][0]["status"] == "shared_saved_capture_shard"
    context = pooled["ranking"]["context"]
    assert context["family_split_sha256"] == file_hash(split)
    assert context["trace_sha256"] is None and context["input_sha256"] is None
    assert {s["trace_sha256"]: s["case_ids_in_trace_order"] for s in context["capture_shards"]} == {
        file_hash(a): [r["case_id"] for r in runs[::2]], file_hash(b): [r["case_id"] for r in runs[1::2]]}
    assert run("--trace", b, "--shard", a) == 0
    reverse = json.loads(output.read_bytes())
    assert reverse["ranking"] == pooled["ranking"]


def test_cohort_rejects_overlap_mismatch_incomplete_split_and_output_collisions(tmp_path):
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_bytes())
    first, last = trace["runs"][0], trace["runs"][-1]
    a = write(tmp_path / "a.json", {**trace, "runs": [first]})
    b = write(tmp_path / "b.json", {**trace, "runs": [last]})
    assignment = {"discovery": [first["family"]], "heldout": [last["family"]]}
    split = write(tmp_path / "split.json", assignment)
    output = tmp_path / "result.json"
    args = ["localize", "--trace", str(a), "--shard", str(b), "--family-split", str(split)]
    for collision in (a, b, split, tmp_path / last["native_image"]["path"]):
        before = file_hash(collision)
        assert main([*args, "--out", str(collision)]) == 2
        assert file_hash(collision) == before
    for invalid in ({"discovery": [], "heldout": assignment["heldout"]},
                    {**assignment, "heldout": [first["family"], last["family"]]},
                    {**assignment, "heldout": ["unknown"]}):
        write(split, invalid)
        assert main([*args, "--out", str(output)]) == 2
    write(split, assignment)
    for change in ({"runs": [first]}, {"settings": {**trace["settings"], "steps": 99}},
                   {"code": {**trace["code"], "source_tree_sha256": None}}):
        write(b, {**trace, "runs": [last], **change})
        assert main([*args, "--out", str(output)]) == 2
    assert not output.exists()


def test_regrouped_rows_cannot_replicate_but_fresh_partial_capture_keeps_frozen_split(tmp_path, monkeypatch):
    source = (ARCHIVE.parents[2] / "fixtures.jsonl").read_bytes().splitlines(keepends=True)[:16]
    primary = tmp_path / "primary"
    replica = tmp_path / "replica"
    for folder, lines in ((primary, source), (replica, source[:12])):
        folder.mkdir()
        prompts = folder / "cases.jsonl"
        prompts.write_bytes(b"".join(lines))
        assert main(["inspect", "--model", "fixture:shapes", "--prompts", str(prompts), "--steps", "4",
                     "--threads", "1", "--quiet", "--out", str(folder)]) == 0
    trace = json.loads((primary / "trace.json").read_bytes())
    rows = trace["runs"]
    a = write(primary / "a.json", {**trace, "runs": rows[:8]})
    b = write(primary / "b.json", {**trace, "runs": rows[8:]})
    families = sorted({r["family"] for r in rows})
    split = write(tmp_path / "frozen.json", {"discovery": families[::2], "heldout": families[1::2]})
    out = tmp_path / "pooled.json"
    args = ["localize", "--trace", str(a), "--shard", str(b), "--family-split", str(split), "--out", str(out)]

    renamed = [{**r, "case_id": "copy-" + r["case_id"]} for r in rows]
    combined_copy = write(primary / "reboxed.json", {**trace, "runs": renamed})
    # Even a wrapper with different batch timestamps carries the same paired execution durations.
    changed_wrapper = {**trace, "started_utc": "2026-01-01T08:00:00Z", "ended_utc": "2026-01-01T09:00:00Z"}
    one_copy = write(primary / "renamed.json", {**changed_wrapper, "runs": [renamed[0]]})
    assert main([*args, "--shard", str(one_copy)]) == 2
    assert not out.exists()

    fresh = json.loads((replica / "trace.json").read_bytes())
    assert [(r["case_id"], r["native_image"]["sha256"]) for r in fresh["runs"]] == [
        (r["case_id"], r["native_image"]["sha256"]) for r in rows[:12]]
    frozen = split.read_bytes()
    frozen_sha256 = file_hash(split)
    label_cases = localization_report.label_cases

    def edit_split_during_analysis(*values, **options):
        split.write_text("null", encoding="utf-8")
        return label_cases(*values, **options)

    with monkeypatch.context() as patch:
        patch.setattr(localization_report, "label_cases", edit_split_during_analysis)
        assert main([*args, "--replicate", str(combined_copy), "--replicate", str(replica / "trace.json")]) == 0
    report = json.loads(out.read_bytes())
    assert file_hash(split) != frozen_sha256 == report["ranking"]["context"]["family_split_sha256"]
    split.write_bytes(frozen)
    reboxed, independent = report["validation"]["replications"]
    assert reboxed["context"]["family_split_sha256"] == independent["context"]["family_split_sha256"] == frozen_sha256
    assert reboxed["status"] == "shared_recorded_case_execution" and reboxed["rank_agreement"] is None
    first, second = reboxed["execution_case_ids"]
    assert second == "copy-" + first
    assert independent["status"] == "measured"
    measured_families = {r["family"] for r in fresh["runs"]}
    assignment = independent["family_split"]
    assert assignment["source"] == "projected_explicit_assignment"
    assert assignment["discovery"] == sorted(measured_families.intersection(families[::2]))
    assert assignment["heldout"] == sorted(measured_families.intersection(families[1::2]))

    only_heldout = write(replica / "holdout.json", {**fresh, "runs": [r for r in fresh["runs"]
                                                                       if r["family"] in families[1::2]]})
    assert main([*args, "--replicate", str(only_heldout)]) == 0
    heldout = json.loads(out.read_bytes())["validation"]["replications"][0]
    assert heldout["family_split"]["discovery"] == []
    assert heldout["status"] == "insufficient_shared_case_conditions" and heldout["shared_families"] == []
    newcomer = write(replica / "unknown.json", {**fresh, "runs": [{**fresh["runs"][0], "family": "new"}]})
    previous = file_hash(out)
    assert main([*args, "--replicate", str(newcomer)]) == 2 and file_hash(out) == previous


def test_execution_provenance_requires_comparable_clocks_for_a_repeated_input():
    run = {"case_id": "original", "prompt": "a green circle", "seed": 71}
    batch = {"runs": [run], "started_utc": "2026-01-01T00:00:00Z", "ended_utc": "2026-01-01T00:01:00Z"}
    window = capture_executions(batch)
    copied = capture_executions({**batch, "runs": [{**run, "case_id": "renamed"}],
                                 "started_utc": "2026-01-01T02:00:00+02:00"})
    assert execution_overlap(window, copied) == ("shared_recorded_case_execution", ["original", "renamed"])
    timed = capture_executions({"runs": [{**run, "case_id": "duration-only", "timing_seconds": {"native": .5, "capture": .6}}]})
    assert execution_overlap(window, timed) == ("insufficient_execution_provenance", ["original", "duration-only"])
    assert execution_overlap(window + timed)[0] == "insufficient_execution_provenance"
    assert execution_overlap(window, capture_executions({"runs": [{**run, "seed": 72}]})) == (None, [])


@pytest.fixture
def overlapping_assemblies(tmp_path):
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_bytes())
    a, b, c = [write(tmp_path / f"{i}.json", {**trace, "runs": trace["runs"][start:start+4]})
               for i, start in enumerate((0, 4, 8))]
    def assemble(left, right, name):
        directory = tmp_path / name
        assert main(["assemble", "--trace", str(left), "--shard", str(right), "--out", str(directory)]) == 0
        return directory / "trace.json"
    return a, b, c, assemble(a, b, "ab"), assemble(b, c, "bc")


def test_replication_uses_original_files_with_assemblies_in_either_position(overlapping_assemblies, tmp_path):
    a, b, _, ab, bc = overlapping_assemblies
    result = tmp_path / "localization.json"
    for base, other, status in ((ab, a, "shared_saved_capture_shard"), (a, ab, "shared_saved_capture_shard"),
                                (ab, bc, "shared_saved_capture_shard"), (ab, ab, "same_saved_trace")):
        # If the captures overlap, the family assignment of the base is sufficient.
        # The other assembly can contain additional families outside that assignment.
        families = sorted({r["family"] for r in json.loads(base.read_bytes())["runs"]})
        assignment = write(tmp_path / "split.json", {"discovery": families[::2], "heldout": families[1::2]})
        assert main(["localize", "--trace", str(base), "--replicate", str(other), "--out", str(result),
                     "--family-split", str(assignment)]) == 0
        report = json.loads(result.read_bytes())
        match = report["validation"]["replications"][0]
        assert match["status"] == status and match["rank_agreement"] is None
        for path, context in ((base, report["ranking"]["context"]), (other, match["context"])):
            assert context["trace_sha256"] == file_hash(path)
            if path == ab:
                assert context["input_sha256"] is None
                assert context["cohort_sha256"] == json.loads(ab.read_bytes())["cohort_assembly"]["cohort_sha256"]
                assert [s["trace_sha256"] for s in context["capture_shards"]] == sorted([file_hash(a), file_hash(b)])


def test_localization_flattens_assembled_and_raw_shards_to_one_cohort_identity(overlapping_assemblies, tmp_path):
    a, b, c, ab, bc = overlapping_assemblies
    result = tmp_path / "localization.json"
    contexts = []
    for raw, shards in ((a, [b, c]), (ab, [c]), (a, [bc])):
        args = ["localize", "--trace", str(raw), "--replicate", str(bc), "--out", str(result)]
        for shard in shards:
            args.extend(["--shard", str(shard)])
        assert main(args) == 0
        report = json.loads(result.read_bytes())
        match = report["validation"]["replications"][0]
        assert match["status"] == "shared_saved_capture_shard" and match["rank_agreement"] is None
        contexts.append(report["ranking"]["context"])
    assert contexts[0] == contexts[1] == contexts[2]
    assert [s["trace_sha256"] for s in contexts[0]["capture_shards"]] == sorted(map(file_hash, (a, b, c)))

    assert main(["localize", "--trace", str(a), "--shard", str(b), "--replicate", str(ab), "--out", str(result)]) == 0
    equivalent = json.loads(result.read_bytes())["validation"]["replications"][0]
    assert equivalent["status"] == "same_saved_capture_cohort" and equivalent["rank_agreement"] is None


def test_shard_and_family_split_options_each_change_localize_output(tmp_path):
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_bytes())
    runs = trace["runs"]
    families = sorted({r["family"] for r in runs})
    assignment = {"discovery": families[::2], "heldout": families[1::2]}
    split = write(tmp_path / "split.json", assignment)
    a = write(tmp_path / "a.json", {**trace, "runs": runs[::2]})
    b = write(tmp_path / "b.json", {**trace, "runs": runs[1::2]})
    output = tmp_path / "result.json"

    def localize(*options):
        assert main(["localize", *map(str, options), "--out", str(output)]) == 0
        return json.loads(output.read_bytes())

    # --shard pools another verified capture batch: the cohort identity, cases and rankings change.
    half = localize("--trace", a)
    pooled = localize("--trace", a, "--shard", b)
    assert half["ranking"]["context"]["trace_sha256"] == file_hash(a)
    assert "cohort_sha256" not in half["ranking"]["context"]
    assert pooled["ranking"]["context"]["trace_sha256"] is None
    assert pooled["ranking"]["context"]["cohort_sha256"]
    assert pooled["ranking"]["context"]["cohort_sha256"] != half["ranking"]["context"]["trace_sha256"]
    assert [s["trace_sha256"] for s in pooled["ranking"]["context"]["capture_shards"]] == sorted(map(file_hash, (a, b)))
    assert len(pooled["ranking"]["cases"]) > len(half["ranking"]["cases"])
    assert pooled["ranking"]["split"] != half["ranking"]["split"]
    assert pooled["ranking"]["sites"] != half["ranking"]["sites"]

    # --family-split replaces the seeded split: the frozen assignment and fitted rankings change.
    seeded = localize("--trace", tmp_path / "trace.json")
    frozen = localize("--trace", tmp_path / "trace.json", "--family-split", split)
    assert seeded["ranking"]["split"]["seed"] == 17 and "source" not in seeded["ranking"]["split"]
    assert frozen["ranking"]["split"] == {**assignment, "seed": None, "source": "explicit_assignment"}
    assert frozen["ranking"]["context"]["family_split_sha256"] == file_hash(split)
    assert "family_split_sha256" not in seeded["ranking"]["context"]
    assert frozen["ranking"]["sites"] != seeded["ranking"]["sites"]


def test_pooled_family_split_rejects_missing_duplicate_and_unknown_families_by_name(tmp_path, capsys):
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_bytes())
    runs = trace["runs"]
    families = sorted({r["family"] for r in runs})
    discovery, heldout = families[::2], families[1::2]
    a = write(tmp_path / "a.json", {**trace, "runs": runs[::2]})
    b = write(tmp_path / "b.json", {**trace, "runs": runs[1::2]})
    split = tmp_path / "split.json"
    output = tmp_path / "result.json"
    args = ["localize", "--trace", str(a), "--shard", str(b), "--family-split", str(split), "--out", str(output)]
    cases = (
        ({"discovery": discovery, "heldout": heldout[1:]}, f"missing captured families: {heldout[0]}"),
        ({"discovery": discovery, "heldout": [discovery[0], *heldout[1:]]}, f"more than once: {discovery[0]}"),
        ({"discovery": [*discovery, "ghost-family"], "heldout": heldout}, "not present in the capture: ghost-family"),
    )
    for assignment, expected in cases:
        write(split, assignment)
        assert main(args) == 2
        assert expected in capsys.readouterr().err
        assert not output.exists()


def test_pooled_shards_reject_one_normalized_prompt_in_two_families(tmp_path, capsys):
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_bytes())
    runs = trace["runs"]
    families = sorted({r["family"] for r in runs})
    a = write(tmp_path / "a.json", {**trace, "runs": runs[::2]})
    clash = {**runs[1], "case_id": "clash-case", "family": "other-family",
             "normalized_prompt_sha256": runs[0]["normalized_prompt_sha256"], "seed": runs[0]["seed"] + 1}
    b = write(tmp_path / "b.json", {**trace, "runs": [*runs[1::2], clash]})
    split = write(tmp_path / "split.json", {"discovery": [*families[::2], "other-family"],
                                            "heldout": families[1::2]})
    output = tmp_path / "result.json"
    for extra in ([], ["--family-split", str(split)]):
        assert main(["localize", "--trace", str(a), "--shard", str(b), *extra, "--out", str(output)]) == 2
        assert "same prompt appears in multiple families" in capsys.readouterr().err
        assert not output.exists()


def test_pooled_family_split_rejects_missing_duplicate_and_unknown_families_by_name(tmp_path, capsys):
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_bytes())
    runs = trace["runs"]
    families = sorted({r["family"] for r in runs})
    discovery, heldout = families[::2], families[1::2]
    a = write(tmp_path / "a.json", {**trace, "runs": runs[::2]})
    b = write(tmp_path / "b.json", {**trace, "runs": runs[1::2]})
    split = tmp_path / "split.json"
    output = tmp_path / "result.json"
    args = ["localize", "--trace", str(a), "--shard", str(b), "--family-split", str(split), "--out", str(output)]
    cases = (
        ({"discovery": discovery, "heldout": heldout[1:]}, f"missing captured families: {heldout[0]}"),
        ({"discovery": discovery, "heldout": [discovery[0], *heldout[1:]]}, f"more than once: {discovery[0]}"),
        ({"discovery": [*discovery, "ghost-family"], "heldout": heldout}, "not present in the capture: ghost-family"),
    )
    for assignment, expected in cases:
        write(split, assignment)
        assert main(args) == 2
        assert expected in capsys.readouterr().err
        assert not output.exists()


def test_pooled_shards_reject_one_normalized_prompt_in_two_families(tmp_path, capsys):
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_bytes())
    runs = trace["runs"]
    families = sorted({r["family"] for r in runs})
    a = write(tmp_path / "a.json", {**trace, "runs": runs[::2]})
    clash = {**runs[1], "case_id": "clash-case", "family": "other-family",
             "normalized_prompt_sha256": runs[0]["normalized_prompt_sha256"], "seed": runs[0]["seed"] + 1}
    b = write(tmp_path / "b.json", {**trace, "runs": [*runs[1::2], clash]})
    split = write(tmp_path / "split.json", {"discovery": [*families[::2], "other-family"],
                                            "heldout": families[1::2]})
    output = tmp_path / "result.json"
    for extra in ([], ["--family-split", str(split)]):
        assert main(["localize", "--trace", str(a), "--shard", str(b), *extra, "--out", str(output)]) == 2
        assert "same prompt appears in multiple families" in capsys.readouterr().err
        assert not output.exists()
