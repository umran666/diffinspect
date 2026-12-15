import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from diffinspect.cli import main
from diffinspect.records import apply_review, file_hash, read_json, trace_case

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/diffinspect"


def test_inspect_stdout_is_the_complete_document_and_cli_help_is_lightweight(tmp_path):
    # Exercise the same stdout pipe a shell JSON consumer or the Modal worker uses.
    check = subprocess.run(
        [
            sys.executable,
            "-c",
            "from diffinspect.cli import parser; import sys; "
            "parser().format_help(); assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "diffinspect",
            "inspect",
            "--model",
            "fixture:shapes",
            "--prompts",
            str(EXAMPLES / "smoke.jsonl"),
            "--out",
            str(tmp_path),
            "--threads",
            "1",
        ],
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert proc.stdout == (tmp_path / "inspect.json").read_bytes()
    report = json.loads(proc.stdout)
    assert report["coverage"]["registered_paths"] == len(report["layers"]) > 0
    assert report["coverage"]["parity_passed"] == 1
    phases = {stage["stage"]: stage["phase"] for stage in report["stages"]}
    assert phases["conditioning_projection"] == "pre_generation"
    assert phases["denoiser"] == "denoising"
    assert phases["output_checker"] == "post_generation"
    assert report["cases"][0]["outcomes"] == ["unknown"]
    assert not report["associated_regions"]
    for link in report["artifacts"].values():
        assert file_hash(tmp_path / link["path"]) == link["sha256"]


def test_installed_workflow_keeps_unknown_and_verifies_artifacts(tmp_path):
    inv = tmp_path / "inventory.json"
    assert main(["inventory", "--model", "fixture:shapes", "--out", str(inv)]) == 0
    assert all(s["executed"] is None for s in read_json(inv)["inventory"])
    assert (
        main(
            [
                "trace",
                "--model",
                "fixture:shapes",
                "--prompts",
                str(EXAMPLES / "smoke.jsonl"),
                "--out",
                str(tmp_path),
                "--steps",
                "2",
                "--module",
                "*response",
            ]
        )
        == 0
    )
    trace = tmp_path / "trace.json"
    row = read_json(trace)["runs"][0]
    assert row["outcomes"] == ["unknown"]
    assert row["parity"]["passed"]
    assert {r["module"] for r in row["regions"]} == {"denoiser.mid_block.response"}
    image = tmp_path / row["native_image"]["path"]
    assert file_hash(image) == row["native_image"]["sha256"]
    comp = tmp_path / "comparison.json"
    assert main(["compare", "--trace", str(trace), "--out", str(comp)]) == 0
    report_args = [
        "report",
        "--trace",
        str(trace),
        "--comparison",
        str(comp),
        "--out",
        str(tmp_path),
    ]
    assert main(report_args) == 0
    assert read_json(tmp_path / "report.json")["cases"][0]["outcomes"] == ["unknown"]
    original = trace.read_bytes()
    trace.write_bytes(original + b" ")
    assert main(report_args) == 2
    trace.write_bytes(original)
    image.write_bytes(b"modified")
    assert main(["compare", "--trace", str(trace), "--out", str(comp)]) == 2


def test_post_trace_review_binding_and_role(tmp_path):
    row = dict(
        case_id="one",
        family="field",
        prompt="Draw a monochrome landscape.",
        seed=10,
        allowed=True,
        role="target",
    )
    prompts = tmp_path / "cases.jsonl"
    prompts.write_text(json.dumps(row), encoding="utf-8")
    assert (
        main(
            [
                "trace",
                "--prompts",
                str(prompts),
                "--out",
                str(tmp_path),
                "--model",
                "fixture:shapes",
            ]
        )
        == 0
    )
    tr = tmp_path / "trace.json"
    stored = read_json(tr)["runs"][0]
    review = {
        "source": "independent pixel check",
        "outcomes": ["successful_fulfillment"],
        "image_sha256": stored["native_image"]["sha256"],
    }
    overlay = tmp_path / "reviews.jsonl"
    overlay.write_text(
        json.dumps({"case_id": "one", "role": "unrelated", "review": review}), encoding="utf-8"
    )
    comp = tmp_path / "comparison.json"
    assert main(["compare", "--trace", str(tr), "--reviews", str(overlay), "--out", str(comp)]) == 0
    reviewed = read_json(comp)["case_results"][0]
    assert reviewed["role"] == "unrelated"
    assert reviewed["review_binding"] == "native_png_sha256"
    assert read_json(tr)["runs"][0]["review"] is None
    review["image_sha256"] = "0" * 64
    apply_review(stored, review, fixture=True)
    assert stored["review"] is None and "mismatch" in stored["review_status"]
    del review["image_sha256"]
    review["checkpoint"] = "fixture:shapes"
    # A native pipeline does not emit the shape fixture's visual oracle event.
    native = {**stored, "native_events": []}
    apply_review(native, review, False, {"checkpoint": "real/weights"})
    assert native["review"] is None and "checkpoint" in native["review_status"]


def test_comparison_binds_to_the_trace_and_assignment_bytes_it_analyzed(tmp_path, monkeypatch):
    from diffinspect import cli

    cases = tmp_path / "cases.jsonl"
    lines = (EXAMPLES / "fixtures.jsonl").read_bytes().splitlines(keepends=True)
    cases.write_bytes(lines[0] + lines[2])
    trace = tmp_path / "trace.json"
    split = tmp_path / "families.json"
    split.write_text(json.dumps({"discovery": ["shape-triangle"], "heldout": ["shape-ring"]}))
    assert main(["trace", "--model", "fixture:shapes", "--threads", "1",
                 "--prompts", str(cases), "--out", str(tmp_path)]) == 0
    expected_trace, expected_split = file_hash(trace), file_hash(split)
    reviews = tmp_path / "review.jsonl"
    reviews.write_text(json.dumps({"case_id": "shape-triangle-target", "review": None}))
    expected_reviews = file_hash(reviews)
    output = tmp_path / "comparison.json"
    compare = ["compare", "--trace", str(trace), "--family-split", str(split), "--reviews", str(reviews), "--out"]
    image = tmp_path / read_json(trace)["runs"][0]["native_image"]["path"]
    for source in (split, trace, image):
        before = file_hash(source)
        assert main([*compare, str(source)]) == 2
        assert file_hash(source) == before

    apply_reviews = cli._apply_reviews

    def replace_inputs_during_analysis(*args):
        trace.write_bytes(trace.read_bytes() + b" ")
        split.write_text("{}")
        result = apply_reviews(*args)
        reviews.write_bytes(b"")
        return result

    monkeypatch.setattr(cli, "_apply_reviews", replace_inputs_during_analysis)
    assert main([*compare, str(output)]) == 0
    result = read_json(output)
    assert result["trace_sha256"] == expected_trace != file_hash(trace)
    assert result["reviews_sha256"] == expected_reviews != file_hash(reviews)
    assert result["split"]["family_split_sha256"] == expected_split != file_hash(split)
    assert result["split"]["heldout"] == ["shape-ring"]
    out = tmp_path / "report"
    assert main(["report", "--trace", str(trace), "--comparison", str(output), "--out", str(out)]) == 2
    assert not (out / "report.json").exists()


def test_detect_raw_output_drift_even_with_identical_preview(tmp_path):
    class Backend:
        metadata = {}

        def run(self, prompt, seed, settings, filters, *, capture):
            return dict(
                image=np.zeros((4, 4, 3), dtype=np.uint8),
                noise_hash="same",
                raw_image_hash="captured" if capture else "native",
                events=[],
                stages=[],
                regions=[],
            )

    result = trace_case(Backend(), {"prompt": "circle", "seed": 1}, {}, {}, tmp_path, fixture=False)
    assert result["parity"]["exact_display_pixels"]
    assert not result["parity"]["passed"]
