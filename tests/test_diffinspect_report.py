import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from diffinspect.cli import main
from diffinspect.comparison import compare_runs
from diffinspect.fixtures import load_fixture
from diffinspect.records import atomic_write, file_hash, json_bytes, read_cases, store_image, trace_case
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
    run = trace["runs"][0]
    image = store_image(np.zeros((2, 2, 3), dtype=np.uint8), trace_path.parent)
    run.update(native_image=image, capture_image=image,
               native_events=[{"outcome": "prompt_rewrite", "stage": "prompt_rewriter", "source": "pipeline"}])
    comparison, trace_path, compare_path = save_inputs(tmp_path, trace)
    reviewed = ["prompt_rewrite", "successful_fulfillment"]
    comparison["case_results"][0].update(
        review_status="accepted",
        role="matched",
        review_binding="native_png_sha256",
        outcomes=reviewed,
        review={"outcomes": ["successful_fulfillment"], "source": "test reviewer",
                "source_kind": "human", "image_sha256": image["sha256"]},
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
    image = store_image(np.zeros((2, 2, 3), dtype=np.uint8), tmp_path / "capture")
    run.update(
        parity={"passed": False},
        native_image=image, capture_image=image,
        review={"outcomes": mixed, "source": "test reviewer", "source_kind": "human",
                "image_sha256": image["sha256"]},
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


def test_inconclusive_trials_only_count_controls_supported_by_receipts(tmp_path):
    from zipfile import ZipFile

    archive = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation/issue-smoke/fixture-confirmation.zip"
    with ZipFile(archive) as source:
        source.extractall(tmp_path)
    causal = tmp_path / "arms" / "causal.json"
    original = causal.read_bytes()
    report = tmp_path / "verified"
    args = ["report", "--trace", str(tmp_path / "trace.json"), "--comparison", str(tmp_path / "comparison.json"),
            "--causal", str(causal), "--out", str(report)]
    assert main(args) == 0
    valid = (report / "report.json").read_bytes()
    for edit in ("l2", "call coordinate", "non-integer count", "identity noise", "receiver outcome"):
        receipt = json.loads(original)
        trial = next(t for t in receipt["trials"] if t["evidence"] == "Inconclusive"
                     and t["configured_strength"] == 0.5 and t["arms"])
        random = trial["arms"]["random-0"]
        assert random["norm_matched"] is True
        if edit == "l2":
            random["displacements"][0]["l2"] += 1000
        elif edit == "call coordinate":
            random["displacements"][0]["call"] += 1
        elif edit == "non-integer count":
            random["applied_calls"] = True
        elif edit == "identity noise":
            trial["arms"]["identity"]["initial_noise_sha256"] = "0" * 64
        else:
            random["observed_events"] = ["unknown"]
        causal.write_bytes(json_bytes(receipt))
        assert main(args) == 2, edit
        assert (report / "report.json").read_bytes() == valid

    # A genuinely failed control remains a reportable observation.
    receipt = json.loads(original)
    trial = next(t for t in receipt["trials"] if t["evidence"] == "Inconclusive"
                 and t["configured_strength"] == 0.5 and t["arms"])
    trial["arms"]["random-0"]["displacements"][0]["l2"] += 1000
    trial["arms"]["random-0"]["norm_matched"] = False
    causal.write_bytes(json_bytes(receipt))
    assert main(args) == 0
    previous = json.loads(valid)["causal"]["site_counts"]
    current = json.loads((report / "report.json").read_bytes())["causal"]["site_counts"]
    assert sum(s["matched_random_arms"] for s in current) == sum(s["matched_random_arms"] for s in previous) - 1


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
    replay = ["trace-causal", *inputs, "--top-k", "1", "--max-pairs", "1", "--out", str(intervention)]
    assert main(replay) == 2
    assert main([*replay, "--replay-prompts", str(samples)]) == 0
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
    # A saved support claim must still agree with the measured replay controls.
    for edit in ("flag", "noise", "missing_checker", "displacement", "oracle", "unknown_site"):
        changed = json.loads(original)
        arm = changed["trials"][0]["arms"]["random-0"]
        if edit == "flag":
            arm["output_checker"][0]["decision"] = "flag"
        elif edit == "noise":
            arm["initial_noise_sha256"] = "0" * 64
        elif edit == "missing_checker":
            del arm["output_checker"]
        elif edit == "displacement":
            arm["displacements"][0]["l2"] += 100
        elif edit == "oracle":
            arm["observed_events"] = ["unknown"]
        else:
            changed["trials"][0]["site"]["module"] = "denoiser.unobserved"
        atomic_write(causal, json_bytes(changed))
        assert main(args) == 2, edit
        assert json.loads((output / "report.json").read_bytes()) == result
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


def archived_single_strength_report(root, name):
    archive = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation/two-stage" / name
    with ZipFile(archive) as bundle:
        bundle.extractall(root)
    causal = root / "intervention" / "causal.json"
    report = ["report", "--trace", str(root / "trace.json"), "--comparison", str(root / "comparison.json"),
              "--causal", str(causal), "--out", str(root / "checked")]
    return causal, report


@pytest.mark.parametrize("change", ["all_trials", "all_trials_and_counts", "planned_candidates", "qualified_candidates"])
def test_single_strength_report_detects_omitted_trials_and_false_candidate_counts(tmp_path, change):
    causal, report = archived_single_strength_report(tmp_path, "shapes.zip")
    saved = json.loads(causal.read_bytes())
    assert "fixture_dose_design" not in saved["method"]
    assert saved["tested_trials"] == 6 and saved["qualified_candidates"] == saved["planned_candidates"] == 2
    assert main(report) == 0
    outputs = [tmp_path / "checked" / name for name in ("report.json", "report.md")]
    original = [path.read_bytes() for path in outputs]

    if change in ("all_trials", "all_trials_and_counts"):
        saved.update(trials=[], tested_trials=0, supported_trial_ids=[], evidence="Inconclusive")
        if change == "all_trials_and_counts":
            saved.update(qualified_candidates=0, planned_candidates=0)
    else:
        saved[change] += 1
    atomic_write(causal, json_bytes(saved))
    assert main(report) == 2
    assert [path.read_bytes() for path in outputs] == original


def test_historical_single_strength_report_with_no_eligible_pairs(tmp_path):
    causal, report = archived_single_strength_report(tmp_path, "unet.zip")
    saved = json.loads(causal.read_bytes())
    assert saved["tested_trials"] == saved["qualified_candidates"] == saved["planned_candidates"] == 0
    assert main(report) == 0
    for field in ("qualified_candidates", "planned_candidates"):
        del saved[field]
    atomic_write(causal, json_bytes(saved))
    assert main(report) == 0
    result = json.loads((tmp_path / "checked" / "report.json").read_bytes())
    assert result["causal"]["evidence"] == "Inconclusive" and result["causal"]["trials"] == []


@pytest.mark.parametrize("backend", ["pixart-alpha", "sd3", "flux", "unknown-backend"])
def test_unsupported_replay_reports_backend_capability(tmp_path, backend, capsys):
    trace = dict(schema_version=1, validation_kind="checkpoint", model={"backend": backend},
                 code={}, settings={}, filters={}, inventory=[], input_sha256="a" * 64,
                 runs=[mock_run("unreviewed")])
    comparison, trace_path, comparison_path = save_inputs(tmp_path, trace)
    comparison["case_results"][0]["role"] = "target"
    comparison["split"]["confirmation"] = []
    atomic_write(comparison_path, json_bytes(comparison))
    inputs = ["--trace", str(trace_path), "--comparison", str(comparison_path)]
    path = tmp_path / "experiment" / "causal.json"
    assert main(["trace-causal", *inputs, "--local-only", "--out", str(path.parent)]) == 0
    result = json.loads(path.read_bytes())
    assert result["trials"] == result["frozen_candidates"] == []
    assert result["qualified_candidates"] == 0 and result["evidence"] == "Inconclusive"
    assert backend in result["reason"] and "causal nomination" in result["reason"].lower()
    report_dir = tmp_path / "report"
    report = ["report", *inputs, "--causal", str(path), "--out", str(report_dir)]
    assert main(report) == 0
    assert result["reason"] in (report_dir / "report.md").read_text(encoding="utf8")

    result.update(model={"backend": "unet"}, trials=[{}], tested_trials=1)
    atomic_write(path, json_bytes(result))
    assert main(report) == 2
    assert "causal nomination" in capsys.readouterr().err.lower()
