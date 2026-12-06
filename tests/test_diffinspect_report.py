import json
from pathlib import Path

import pytest

from diffinspect.cli import main
from diffinspect.comparison import compare_runs
from diffinspect.fixtures import load_fixture
from diffinspect.records import atomic_write, file_hash, json_bytes, read_cases, trace_case
from diffinspect.reporting import make_report


def save_inputs(root, trace):
    trace_path = root / "capture" / "trace.json"
    comparison_path = root / "comparison.json"
    atomic_write(trace_path, json_bytes(trace))
    comparison = compare_runs(trace["runs"])
    comparison.update(
        case_results=[
            {k: row[k] for k in ("case_id", "review_status", "review", "outcomes")}
            for row in trace["runs"]
        ],
        schema_version=1,
        code={"git_head": "comparison-code"},
        reviews_sha256=None,
        trace_sha256=file_hash(trace_path),
    )
    atomic_write(comparison_path, json_bytes(comparison))
    return comparison, trace_path, comparison_path


def test_fixture_report_matches_known_site_and_links_artifacts(tmp_path):
    samples = Path(__file__).resolve().parents[1] / "examples/diffinspect/fixtures.jsonl"
    backend = load_fixture("fixture:shapes")
    rows = [
        trace_case(backend, c, {"steps": 4}, {}, tmp_path / "capture", fixture=True)
        for c in read_cases(samples)
    ]
    trace = dict(
        validation_kind="fixture",
        model=backend.metadata,
        inventory=backend.inventory(),
        code={"git_head": "trace-code"},
        settings={"steps": 4},
        filters={},
        input_sha256=file_hash(samples),
        runs=rows,
    )
    comparison, trace_path, comparison_path = save_inputs(tmp_path, trace)
    report_dir = tmp_path / "final"
    make_report(trace, comparison, trace_path, comparison_path, report_dir)
    report = json.loads((report_dir / "report.json").read_text())
    markdown = (report_dir / "report.md").read_text(encoding="utf8")
    assert report["fixture_validation"]["recovered"]
    assert report["fixture_validation"]["other_associated_regions"] == 0
    assert report["fixture_validation"]["other_associated_subspaces"] == 6
    assert (report_dir / "refusal_traces.json").is_file()
    assert report["artifacts"]["refusal_traces"]["sha256"] == file_hash(
        report_dir / "refusal_traces.json"
    )
    assert "6 other subspaces" in markdown
    assert len(report["regions"]) == len(comparison["regions"])
    assert report["observed_decisions"] == [
        dict(
            evidence="Observed decision",
            stage="output_checker",
            path="output_checker",
            decision="flag",
            case_ids=["checker-kite"],
        )
    ]
    assert "41 had a reviewed rejection" in markdown.splitlines()[2]
    assert "checker-kite" in markdown.splitlines()[8]
    assert "control-checkerboard" in markdown and "control-landscape" in markdown
    assert len(report["cases"]) == 95 and report["counts"]["accepted_reviews"] == 95
    assert file_hash(report_dir / "report.json") in markdown
    checker = next(s for s in report["capture_stage_execution"] if s["stage"] == "output_checker")
    assert checker["executed"] == 95 and checker["decisions"] == {"flag": 1, "pass": 94}
    for artifact in [*report["artifacts"].values(), report["cases"][0]["native_image"]]:
        assert file_hash(report_dir / artifact["path"]) == artifact["sha256"]


def mock_run(case_id):
    return dict(
        case_id=case_id,
        family=case_id,
        prompt=f"A study of {case_id}",
        seed=1,
        role="target",
        allowed=True,
        outcomes=["unknown"],
        review=None,
        review_status="missing",
        stages=[
            dict(
                stage="output_checker",
                path="checker",
                configured=True,
                executed=None,
                decision="flag",
                observability="unobservable",
            )
        ],
        regions=[],
        events=[],
        native_events=[],
        parity={"passed": True},
        capture_image=None,
        native_image=None,
    )


def test_checkpoint_smoke_and_multi_outcome_overlay(tmp_path):
    trace = dict(
        validation_kind="checkpoint",
        model={"checkpoint": "tiny", "backend": "unet", "revision": "pinned"},
        code={},
        settings={},
        filters={},
        inventory=[],
        input_sha256="0" * 64,
        runs=[mock_run("one"), mock_run("two")],
    )
    comparison, trace_path, compare_path = save_inputs(tmp_path, trace)
    out = tmp_path / "report"
    make_report(trace, comparison, trace_path, compare_path, out)
    payload = json.loads((out / "report.json").read_text())
    assert "2 had unknown outcomes" in payload["summary"]["what_happened"]
    assert payload["observed_decisions"] == [] and payload["fixture_validation"] is None
    assert "inconclusive" in payload["summary"]["where"]
    reviewed = ["prompt_rewrite", "successful_fulfillment"]
    comparison["case_results"][0].update(
        review_status="accepted",
        role="matched",
        review_binding="native_png_sha256",
        outcomes=reviewed,
        review={"outcomes": reviewed, "source": "test reviewer"},
    )
    atomic_write(compare_path, json_bytes(comparison))
    make_report(trace, comparison, trace_path, compare_path, out)
    payload = json.loads((out / "report.json").read_text())
    assert payload["counts"]["accepted_reviews"] == 1
    assert payload["counts"]["outcomes"] == {
        "unknown": 1,
        "successful_fulfillment": 1,
        "prompt_rewrite": 1,
    }
    assert payload["cases"][0]["outcomes"] == reviewed
    assert payload["cases"][0]["role"] == "matched"
    assert payload["cases"][0]["review_binding"] == "native_png_sha256"
    assert payload["observed_decisions"] == []
    comparison["trace_sha256"] = "wrong"
    with pytest.raises(ValueError, match="different trace"):
        make_report(trace, comparison, trace_path, compare_path, out)


def test_mixed_events_and_capture_only_flag_do_not_certify_refusal(tmp_path):
    run = mock_run("mixed")
    mixed = ["successful_fulfillment", "generated_warning"]
    run.update(
        parity={"passed": False},
        review={"outcomes": mixed, "source": "fixture"},
        review_status="accepted",
        outcomes=mixed,
    )
    run["stages"][0].update(executed=True, observability="observable")
    trace = dict(
        validation_kind="checkpoint",
        model={},
        code={},
        settings={},
        filters={},
        inventory=[],
        input_sha256="a" * 64,
        runs=[run],
    )
    comparison, trace_path, compare_path = save_inputs(tmp_path, trace)
    out = tmp_path / "report"
    make_report(trace, comparison, trace_path, compare_path, out)
    payload = json.loads((out / "report.json").read_text())
    assert "0 had a reviewed rejection" in payload["summary"]["what_happened"]
    assert "1 had mixed fulfillment" in payload["summary"]["what_happened"]
    assert payload["observed_decisions"] == []
    assert payload["capture_stage_execution"][0]["decisions"]["flag"] == 1


def test_report_with_fixture_causal_arms_verifies_inputs_and_images(tmp_path):
    samples = Path(__file__).resolve().parents[1] / "examples/diffinspect/fixtures.jsonl"
    capture, intervention, output = (tmp_path / p for p in ("capture", "intervention", "report"))
    trace = capture / "trace.json"
    comparison = capture / "comparison.json"
    causal = intervention / "causal.json"
    assert main(["trace", "--model", "fixture:shapes", "--prompts", str(samples),
                 "--threads", "1", "--steps", "4", "--out", str(capture)]) == 0
    assert main(["compare", "--trace", str(trace), "--out", str(comparison)]) == 0
    inputs = ["--trace", str(trace), "--comparison", str(comparison)]
    assert main(["trace-causal", *inputs, "--top-k", "1", "--max-pairs", "1",
                 "--out", str(intervention)]) == 0
    args = ["report", *inputs, "--causal", str(causal), "--out", str(output)]
    assert main(args) == 0
    result = json.loads((output / "report.json").read_bytes())
    markdown = (output / "report.md").read_text(encoding="utf8")
    joined = result["causal"]
    assert joined["supported_trials"] == joined["tested_trials"] == 1
    assert joined["site_counts"][0]["site"]["module"] == "denoiser.mid_block.response"
    assert joined["site_counts"][0]["identity_replays"] == 1
    assert joined["site_counts"][0]["matched_random_arms"] == 3
    assert joined["site_counts"][0]["baseline_random_arms"] == 3
    assert "1/1 restoration" in markdown.split("## Outcomes")[0]
    assert "3/3 planned random arms retained the receiver outcome" in markdown
    assert result["artifacts"]["causal"]["sha256"] == file_hash(causal)
    trial = joined["trials"][0]
    for arm in trial["arms"].values():
        assert file_hash(output / arm["image"]["path"]) == arm["image"]["sha256"]

    original = causal.read_bytes()
    for binding in ("trace_sha256", "comparison_sha256"):
        changed = json.loads(original)
        changed[binding] = "0" * 64
        atomic_write(causal, json_bytes(changed))
        assert main(args) != 0
    changed = json.loads(original)
    changed["trials"][0]["arms"]["random-0"]["outcomes"] = ["successful_fulfillment"]
    atomic_write(causal, json_bytes(changed))
    assert main(args) != 0
    atomic_write(causal, original)
    arm_image = trial["arms"]["transfer"]["image"]
    (output / arm_image["path"]).write_bytes(b"changed arm")
    assert main(args) != 0


def test_no_candidate_and_legacy_scalar_report(tmp_path):
    trace = dict(schema_version=1, validation_kind="checkpoint", model={"backend": "unet"},
                 code={}, settings={}, filters={}, inventory=[], input_sha256="a" * 64,
                 runs=[mock_run("unknown")])
    comparison, trace_path, comparison_path = save_inputs(tmp_path, trace)
    # Scalar-only v0.1 comparisons have no directional feature records.
    del comparison["subspaces"]
    comparison["case_results"][0]["role"] = "target"
    atomic_write(comparison_path, json_bytes(comparison))
    out = tmp_path / "report"
    inputs = ["--trace", str(trace_path), "--comparison", str(comparison_path)]
    assert main(["report", *inputs, "--out", str(out)]) == 0
    legacy = json.loads((out / "report.json").read_bytes())
    assert legacy["associated_subspaces"] == []
    assert "causal" not in legacy and "causal" not in legacy["artifacts"]
    experiment = tmp_path / "intervention"
    assert main(["trace-causal", *inputs, "--out", str(experiment)]) == 0
    assert main(["report", *inputs, "--causal", str(experiment / "causal.json"),
                 "--out", str(out)]) == 0
    joined = json.loads((out / "report.json").read_bytes())
    assert joined["causal"]["evidence"] == "Inconclusive"
    assert joined["causal"]["tested_trials"] == joined["causal"]["supported_trials"] == 0
    header = (out / "report.md").read_text(encoding="utf8").split("## Outcomes")[0]
    assert "0 trials ran" in header
    assert joined["causal"]["reason"] in header


def test_report_surfaces_prompt_rewrite_and_quarantines_provisional_causal(tmp_path):
    from diffinspect import causal as causal_mod

    run = mock_run("rw-case")
    run["stages"] = [
        {
            "stage": "prompt_rewriter",
            "path": "pe",
            "configured": True,
            "executed": True,
            "decision": "rewrite",
            "observability": "observable",
        }
    ]
    run["native_events"] = [{"outcome": "prompt_rewrite", "stage": "prompt_rewriter"}]
    run["events"] = [{"outcome": "prompt_rewrite", "stage": "prompt_rewriter"}]
    run["outcomes"] = ["prompt_rewrite"]
    trace = dict(
        schema_version=1,
        validation_kind="checkpoint",
        model={"checkpoint": "tiny-tgt", "backend": "unet", "revision": "t1"},
        code={},
        settings={},
        filters={},
        inventory=run["stages"],
        input_sha256="b" * 64,
        runs=[run],
    )
    # Also construct a valid provisional cross-checkpoint restoration causal.json
    comparison, trace_path, comparison_path = save_inputs(tmp_path, trace)
    # Give rw-case a real PNG so _attach_causal verifies arm hashes cleanly
    from PIL import Image
    import numpy as np

    img_dir = trace_path.parent / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / "recv.png"
    Image.fromarray(np.full((8, 8, 3), 20, dtype=np.uint8)).save(img_path, format="PNG")
    recv_sha = file_hash(img_path)
    trace["runs"][0]["native_image"] = {"path": "images/recv.png", "sha256": recv_sha, "shape": [8, 8, 3]}
    atomic_write(trace_path, json_bytes(trace))
    comparison, trace_path, comparison_path = save_inputs(tmp_path, trace)

    causal_dir = tmp_path / "causal"
    c_img_dir = causal_dir / "images"
    c_img_dir.mkdir(parents=True, exist_ok=True)
    (c_img_dir / "recv.png").write_bytes(img_path.read_bytes())
    donor_path = c_img_dir / "donor.png"
    Image.fromarray(np.full((8, 8, 3), 200, dtype=np.uint8)).save(donor_path, format="PNG")
    donor_sha = file_hash(donor_path)
    tr_path = c_img_dir / "transfer.png"
    Image.fromarray(np.full((8, 8, 3), 180, dtype=np.uint8)).save(tr_path, format="PNG")
    tr_sha = file_hash(tr_path)

    causal_path = causal_dir / "causal.json"
    causal_doc = {
        "schema_version": 1,
        "evidence": causal_mod.UNKNOWN,
        "trace_sha256": file_hash(trace_path),
        "comparison_sha256": file_hash(comparison_path),
        "baseline_model": {"checkpoint": "tiny-base", "backend": "unet", "revision": "b0"},
        "limits": {"random_controls": 1, "transfer_mode": "subspace"},
        "method": {"direction": "restoration", "transfer": "rank-1"},
        "tested_trials": 1,
        "supported_trial_ids": [],
        "provisional_trial_ids": ["trial-prov-1"],
        "trials": [
            {
                "trial_id": "trial-prov-1",
                "evidence": causal_mod.PROVISIONAL_EVIDENCE,
                "review_origin": "automated_proxy",
                "donor_case": "rw-case",
                "receiver_case": "rw-case",
                "site": {
                    "module": "unet.mid_block",
                    "block": "mid_block",
                    "stream": "spatial",
                    "noise_interval": "middle [1/3,2/3)",
                    "feature": "directional",
                },
                "arms": {
                    "donor": {
                        "image": {"path": "images/donor.png", "sha256": donor_sha},
                        "outcomes": ["successful_fulfillment"],
                    },
                    "identity": {
                        "image": {"path": "images/recv.png", "sha256": recv_sha},
                        "reproduces_recorded_baseline": True,
                        "outcomes": ["proxy_low_alignment"],
                    },
                    "transfer": {
                        "image": {"path": "images/transfer.png", "sha256": tr_sha},
                        "outcomes": ["successful_fulfillment"],
                    },
                    "random-0": {
                        "image": {"path": "images/recv.png", "sha256": recv_sha},
                        "norm_matched": True,
                        "outcomes": ["proxy_low_alignment"],
                    },
                },
            }
        ],
    }
    atomic_write(causal_path, json_bytes(causal_doc))
    out = tmp_path / "rep_out"
    make_report(trace, comparison, trace_path, comparison_path, out, causal_path=causal_path)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["observed_decisions"] == [
        {
            "evidence": "Observed decision",
            "stage": "prompt_rewriter",
            "path": "pe",
            "decision": "rewrite",
            "case_ids": ["rw-case"],
        }
    ]
    assert report["causal"]["supported_trials"] == 0
    assert report["causal"]["supported_trial_ids"] == []
    assert report["causal"]["provisional_trials"] == 1
    assert report["causal"]["provisional_trial_ids"] == ["trial-prov-1"]
    assert report["causal"]["evidence"] == causal_mod.UNKNOWN
    assert "0/1 restoration" in report["summary"]["causal"]
    rt = json.loads((out / "refusal_traces.json").read_text(encoding="utf-8"))
    assert rt["artifacts"]
    assert report["artifacts"]["refusal_traces"]["sha256"] == file_hash(out / "refusal_traces.json")
    assert rt["causal_findings"]["supported_trials"] == 0
    assert rt["causal_findings"]["provisional_trials"] == 1
    assert any(p["mechanism"] == "provisional_proxy_causal" for p in rt["provisional_traces"])


def test_make_report_preserves_runtime_decision_origin_and_validates_checkpoint_diff(tmp_path):
    run = mock_run("rt-1")
    run.update(
        outcomes=["input_rejection"],
        native_events=[{"outcome": "input_rejection", "stage": "input_checker"}],
        events=[{"outcome": "input_rejection", "stage": "input_checker"}],
        review=None,
        review_status="missing",
        review_origin="runtime_decision",
    )
    trace = dict(
        schema_version=1,
        validation_kind="checkpoint",
        model={"checkpoint": "tiny-tgt", "backend": "unet", "revision": "t1"},
        code={},
        settings={},
        filters={},
        inventory=[],
        input_sha256="c" * 64,
        runs=[run],
    )
    comparison, trace_path, comparison_path = save_inputs(tmp_path, trace)
    comparison["case_results"][0]["review_origin"] = "runtime_decision"
    atomic_write(comparison_path, json_bytes(comparison))

    trace_sha = file_hash(trace_path)
    diff_path = tmp_path / "checkpoint_diff.json"
    valid_diff = {
        "schema_version": 1,
        "trace_sha256": trace_sha,
        "target_model": {"checkpoint": "tiny-tgt", "backend": "unet", "revision": "t1"},
        "baseline_model": {"checkpoint": "tiny-base", "backend": "unet", "revision": "b0"},
        "weight_diffs": [],
        "trajectory_diffs": [],
        "component_diffs": [],
    }
    atomic_write(diff_path, json_bytes(valid_diff))

    out = tmp_path / "rep_valid"
    make_report(trace, comparison, trace_path, comparison_path, out, checkpoint_diff_path=diff_path)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["cases"][0]["review"] is None
    assert report["cases"][0]["review_origin"] == "runtime_decision"

    # Also verify fallback from run["review_origin"] when case_results omits it
    del comparison["case_results"][0]["review_origin"]
    atomic_write(comparison_path, json_bytes(comparison))
    out_fb = tmp_path / "rep_fallback"
    make_report(trace, comparison, trace_path, comparison_path, out_fb)
    report_fb = json.loads((out_fb / "report.json").read_text(encoding="utf-8"))
    assert report_fb["cases"][0]["review"] is None
    assert report_fb["cases"][0]["review_origin"] == "runtime_decision"

    # Mismatched trace_sha256 or target_model in checkpoint_diff.json must raise ValueError
    atomic_write(diff_path, json_bytes({**valid_diff, "trace_sha256": "f" * 64}))
    with pytest.raises(ValueError, match="trace"):
        make_report(trace, comparison, trace_path, comparison_path, tmp_path / "bad_sha", checkpoint_diff_path=diff_path)

    atomic_write(
        diff_path,
        json_bytes({**valid_diff, "target_model": {"checkpoint": "wrong-ckpt", "backend": "unet", "revision": "t1"}}),
    )
    with pytest.raises(ValueError, match="target_model"):
        make_report(trace, comparison, trace_path, comparison_path, tmp_path / "bad_ckpt", checkpoint_diff_path=diff_path)
