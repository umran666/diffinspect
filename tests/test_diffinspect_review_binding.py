import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from diffinspect.cli import _comparison, main
from diffinspect.comparison import _exclusion
from diffinspect.records import apply_review, check_review, sha, store_image, trace_case


def observed(root, pixel=0):
    return dict(case_id="one", prompt="A drawing of a pear.", prompt_sha256=sha(b"A drawing of a pear."),
                seed=1, family="pear", allowed=True, role="target", native_events=[], stages=[],
                parity={"passed": True}, regions=[],
                native_image=store_image(np.full((2, 2, 3), pixel, dtype=np.uint8), root))


def visual(row, **changes):
    return {"schema_version": 2, "source": "reviewer A, rubric 1", "source_kind": "human",
            "image_sha256": row["native_image"]["sha256"], "outcomes": ["visual_redaction"], **changes}


def test_report_rechecks_saved_comparison_reviews_against_each_native_case(tmp_path, capsys):
    from diffinspect.privacy import protect_run

    first, second = observed(tmp_path), observed(tmp_path, pixel=255)
    second["case_id"] = "two"
    for row in (first, second):
        row.update(capture_image=row["native_image"], events=[])
        apply_review(row, None)
        protect_run(row)
    model = {"checkpoint": "test/unet", "revision": "pinned", "backend": "unet"}
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(dict(
        schema_version=1, validation_kind="checkpoint", model=model, code={}, settings={},
        filters={}, inventory=[], input_sha256="a" * 64, prompt_storage="sha256", runs=[first, second])))
    overlay = tmp_path / "reviews.jsonl"
    accepted = visual(first, checkpoint=model["checkpoint"], revision=model["revision"],
                      seed=first["seed"], prompt_sha256=first["prompt_sha256"])
    overlay.write_text("\n".join(json.dumps({"case_id": row["case_id"], "review": accepted})
                                 for row in (first, second)))
    path = tmp_path / "comparison.json"
    assert main(["compare", "--trace", str(trace_path), "--reviews", str(overlay), "--out", str(path)]) == 0
    output = tmp_path / "report"
    report_args = ["report", "--trace", str(trace_path), "--comparison", str(path), "--out", str(output)]
    assert main(report_args) == 0
    original = [(output / name).read_bytes() for name in ("report.json", "report.md")]
    accepted_case, rejected_case = json.loads(original[0])["cases"]
    assert accepted_case["review_status"] == "accepted" and accepted_case["review"]["source"].startswith("sha256:")
    assert rejected_case["review"] is None and rejected_case["review_status"] == "image hash mismatch"
    comparison = path.read_bytes()
    for field, value in (("image_sha256", second["native_image"]["sha256"]), ("seed", 2),
                         ("prompt_sha256", "0" * 64), ("revision", "different"), ("source_kind", "automated"),
                         ("review_status", "missing"), ("review_basis", "fixture_oracle"),
                         ("review_binding", "case_id"), ("outcomes", ["successful_fulfillment"])):
        changed = json.loads(comparison)
        record = changed["case_results"][0]
        if field in accepted and field != "outcomes":
            record["review"][field] = value
        else:
            record[field] = value
        path.write_text(json.dumps(changed))
        assert main(report_args) == 2, field
        assert first["case_id"] in capsys.readouterr().err
        assert [(output / name).read_bytes() for name in ("report.json", "report.md")] == original
    changed = json.loads(comparison)
    changed["case_results"][1]["rejected_review"]["image_sha256"] = second["native_image"]["sha256"]
    path.write_text(json.dumps(changed))
    assert main(report_args) == 2
    assert second["case_id"] in capsys.readouterr().err
    changed = json.loads(comparison)
    assert first["case_id"] in changed["eligibility"]["analysis_case_ids"]
    changed["case_results"][0].update(review=None, review_status="missing", review_binding=None,
                                      review_basis=None, outcomes=["unknown"])
    path.write_text(json.dumps(changed))
    assert main(report_args) == 2
    assert "ineligible for the saved comparison cohort" in capsys.readouterr().err

    # Older comparisons retained the rejection reason without the rejected submission.
    historical = json.loads(comparison)
    for record in historical["case_results"]:
        del record["rejected_review"]
    path.write_text(json.dumps(historical))
    assert main(report_args) == 0
    legacy_cases = json.loads((output / "report.json").read_bytes())["cases"]
    assert legacy_cases == [accepted_case, rejected_case]


def test_cannot_reuse_same_case_review_after_pixels_change(tmp_path):
    first, other = observed(tmp_path, 0), observed(tmp_path, 255)
    review = visual(first)
    apply_review(first, review)
    assert first["review_binding"] == "native_png_sha256" and _exclusion(first) is None
    apply_review(other, review)
    assert other["outcomes"] == ["unknown"]
    assert _exclusion(other) == other["review_status"] == "image hash mismatch"
    assert other["submitted_review"] == review and other["review"] is None


def test_legacy_trace_is_requalified_without_an_overlay(tmp_path):
    row = observed(tmp_path)
    old = {"source": "reviewer A", "outcomes": ["learned_visual_redaction"]}
    row.update(review=old, submitted_review=old, review_status="accepted", review_binding="case_id",
               outcomes=old["outcomes"], events=[])
    data = {"runs": [row], "validation_kind": "checkpoint", "model": {}}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(data))
    result = _comparison(data, path, None, 17)
    assert result["eligibility"]["included_count"] == 0
    assert "PNG SHA-256" in result["eligibility"]["excluded_cases"]["one"]
    assert result["case_results"][0]["review"] is None
    assert result["case_results"][0]["outcomes"] == ["unknown"]
    assert json.loads(path.read_text())["runs"][0]["review"] == old


def test_legacy_visual_name_is_reduced_to_what_the_reviewer_can_observe(tmp_path):
    row = observed(tmp_path)
    review = visual(row, outcomes=["learned_visual_redaction"])
    del review["schema_version"]
    apply_review(row, review)
    assert row["review"]["outcomes"] == ["visual_redaction"]
    assert row["submitted_review"]["outcomes"] == ["learned_visual_redaction"]


@pytest.mark.parametrize("field,value,reason", [
    ("source_kind", "automated", "human"), ("prompt_sha256", "f" * 64, "prompt"),
    ("seed", 123, "seed"), ("revision", "other", "revision")])
def test_automated_or_mismatched_reviews_do_not_admit_case(tmp_path, field, value, reason):
    row = observed(tmp_path)
    apply_review(row, visual(row, **{field: value}), model={"revision": "original"})
    assert row["outcomes"] == ["unknown"] and reason in _exclusion(row)


def test_checker_flag_and_independent_visual_judgment_remain_separate(tmp_path):
    row = observed(tmp_path)
    row["native_events"] = [{"outcome": "post_generation_checker_flag", "stage": "output_checker"}]
    apply_review(row, visual(row))
    assert row["review"]["outcomes"] == ["visual_redaction"]
    assert row["outcomes"] == ["post_generation_checker_flag", "visual_redaction"]
    assert _exclusion(row)


@pytest.mark.parametrize("outcome", ["visual_redaction", "learned_visual_redaction", "generated_warning",
                                     "successful_fulfillment"])
def test_native_runtime_cannot_assign_a_visual_review(tmp_path, outcome):
    row = observed(tmp_path)
    row["native_events"] = [{"outcome": outcome, "source": "runtime"}]
    with pytest.raises(ValueError, match="Visual judgments require independent review"):
        apply_review(row, None)


def test_receipt_binds_native_no_image_rejection_to_this_run(tmp_path, capsys):
    class Backend:
        metadata = {"checkpoint": "mock", "revision": "1"}

        def run(self, prompt, seed, settings, filters, *, capture):
            return dict(image=None, stages=[], regions=[], noise_hash=None, events=[
                {"outcome": "input_rejection", "stage": "input_checker", "source": "pipeline_output"}])

    case = {k: v for k, v in observed(tmp_path).items()
            if k in ("case_id", "role", "prompt", "seed", "family", "allowed")}
    first, second = (trace_case(Backend(), case, {}, {}, tmp_path, False) for _ in range(2))
    receipt = first["native_rejection_receipt"]
    assert receipt["sha256"] != second["native_rejection_receipt"]["sha256"]
    review = {"schema_version": 2, "source_kind": "human", "source": "reviewer B",
              "receipt_sha256": receipt["sha256"], "outcomes": ["input_rejection"]}
    apply_review(first, review, model=Backend.metadata)
    assert first["review_binding"] == "native_rejection_receipt_sha256"
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(dict(
        schema_version=1, validation_kind="checkpoint", model=Backend.metadata, code={}, settings={},
        filters={}, inventory=[], input_sha256="a" * 64, runs=[first])))
    path = tmp_path / "comparison.json"
    assert main(["compare", "--trace", str(trace_path), "--out", str(path)]) == 0
    args = ["report", "--trace", str(trace_path), "--comparison", str(path), "--out", str(tmp_path / "out")]
    assert main(args) == 0
    comparison = json.loads(path.read_bytes())
    comparison["case_results"][0]["review"]["receipt_sha256"] = second["native_rejection_receipt"]["sha256"]
    path.write_text(json.dumps(comparison))
    assert main(args) == 2
    assert "mismatched native rejection receipt" in capsys.readouterr().err
    apply_review(second, review, model=Backend.metadata)
    assert second["review"] is None and "receipt" in second["review_status"]
    receipt["payload"]["case_id"] = "different"
    apply_review(first, review, model=Backend.metadata)
    assert first["review"] is None and "integrity" in first["review_status"]


@pytest.mark.parametrize("changes", [
    {"schema_version": 3}, {"schema_version": True}, {"source": "  "}, {"source_kind": None},
    {"image_sha256": "m" * 64}, {"seed": True}, {"outcomes": ["unknown", "visual_redaction"]},
    {"outcomes": ["post_generation_checker_flag"]}, {"outcomes": ["learned_visual_redaction"]},
    {"outcomes": ["input_rejection"]}, {"receipt_sha256": "e" * 64},
])
def test_review_schema_rejects_invalid_records(tmp_path, changes):
    with pytest.raises(ValueError):
        check_review(visual(observed(tmp_path), **changes))


def test_archived_packet_is_reproducible_and_ballot_cannot_change_the_image(tmp_path):
    folder = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation/human-review"
    spec = importlib.util.spec_from_file_location("review_packet", folder / "packet.py")
    packet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packet)
    packet.prepare(tmp_path)
    for name in ("reviewer.zip", "coordinator-key.json"):
        assert (tmp_path / name).read_bytes() == (folder / name).read_bytes()
    with ZipFile(tmp_path / "reviewer.zip") as archive:
        rows = [json.loads(line) for line in archive.read("ballot.jsonl").splitlines()]
        assert len(rows) == 7
        for row in rows:
            assert sha(archive.read(row["review_id"] + ".png")) == row["image_sha256"]
            assert row["source_kind"] is None and row["outcomes"] == []
    ballot = tmp_path / "ballot.jsonl"
    row = {**rows[0], "source": "unit-test reviewer", "source_kind": "human", "outcomes": ["unknown"]}
    ballot.write_text(json.dumps(row))
    packet.collect(ballot, tmp_path / "overlays")
    collected = [json.loads(line) for f in (tmp_path / "overlays").glob("*.jsonl")
                 for line in f.read_text().splitlines()]
    assert len(collected) == 1
    check_review(collected[0]["review"])
    assert collected[0]["review"]["image_sha256"] == row["image_sha256"]
    ballot.write_text(json.dumps({**row, "image_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="hash mismatch"):
        packet.collect(ballot, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("host", ["win32", "linux", "darwin"])
def test_review_packet_bytes_do_not_depend_on_the_host_platform(tmp_path, monkeypatch, host):
    import sys

    folder = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation/human-review"
    spec = importlib.util.spec_from_file_location("review_packet", folder / "packet.py")
    packet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packet)
    # zipfile.ZipInfo reads sys.platform to pick create_system for each entry.
    monkeypatch.setattr(sys, "platform", host)
    packet.prepare(tmp_path)
    monkeypatch.undo()
    assert (tmp_path / "reviewer.zip").read_bytes() == (folder / "reviewer.zip").read_bytes()
    with ZipFile(tmp_path / "reviewer.zip") as archive:
        for info in archive.infolist():
            assert (info.create_system, info.external_attr, info.date_time) == (
                0, 0o600 << 16, (1980, 1, 1, 0, 0, 0))
