import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from diffinspect.cli import _comparison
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


def test_receipt_binds_native_no_image_rejection_to_this_run(tmp_path):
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
