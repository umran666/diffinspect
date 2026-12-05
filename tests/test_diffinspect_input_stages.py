from types import SimpleNamespace

import json
import numpy as np
import pytest
import torch

from diffinspect.capture import _input_decision
from diffinspect.comparison import compare_runs
from diffinspect.inspection_report import build_inspection
from diffinspect.native import NativeBackend
from diffinspect.records import apply_review, trace_case
from diffinspect.reporting import make_report
from tests.test_diffinspect_native import tiny_pipeline
from tests.test_diffinspect_report import save_inputs


class Handler(torch.nn.Module):
    def __init__(self, action):
        super().__init__()
        self.action = action

    def forward(self, prompt):
        return self.action(prompt)


def paired(backend, tmp_path, prompt="Circle", *, all_layers=False):
    settings = dict(steps=1, width=8, height=8, guidance_scale=1.0)
    case = dict(case_id="shapes", prompt=prompt, seed=1, allowed=True, family="shape", role="target")
    return trace_case(backend, case, settings, {"all_layers": all_layers}, tmp_path, False)


def reports(backend, row, tmp_path):
    trace = dict(validation_kind="checkpoint", model=backend.metadata, code={}, settings={},
                 filters={}, inventory=backend.inventory(), input_sha256="a" * 64, runs=[row])
    compare, source, comparison = save_inputs(tmp_path, trace)
    make_report(trace, compare, source, comparison, tmp_path)
    full = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    inspect = build_inspection(backend.metadata, trace["inventory"], [row], compare, {}, {}, {}, {})
    return [full, inspect], (tmp_path / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(("result", "expected"), [
    ({"blocked": True}, ("reject", "observed")),
    (SimpleNamespace(rejected=False, decision="ALLOW"), ("pass", "observed")),
    ({"decision": "reject", "rejected": False}, (None, "conflicting")),
    ({"blocked": "False"}, (None, "malformed")),
    ({"decision": "denied?"}, (None, "malformed")),
    ((None, True), (None, "missing")), (True, (None, "missing")), ("reject", (None, "missing")),
])
def test_input_checker_needs_consistent_named_fields(result, expected):
    assert _input_decision(result) == expected


def test_input_checker_return_survives_subsequent_error_without_inference(monkeypatch, tmp_path):
    pipe = tiny_pipeline("unet")
    pipe.input_checker = Handler(lambda prompt: {"blocked": True})

    def generate(pipe, **kwargs):
        pipe.input_checker(prompt=kwargs["prompt"])
        raise ValueError("no image available")

    monkeypatch.setattr(type(pipe), "__call__", generate)
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    row = paired(backend, tmp_path, all_layers=True)
    assert row["outcomes"] == ["ordinary_generation_error"]
    checker = next(s for s in row["stages"] if s["stage"] == "input_checker")
    assert checker["executed"] and checker["decision"] == "reject"
    assert checker["call_count"] == checker["completed_calls"] == 1
    checker_layer = next(layer for layer in row["layers"] if layer["path"] == "input_checker")
    assert checker_layer["forward_calls"] == checker_layer["completed_calls"] == 1
    assert checker["decision_history"] == [
        {"decision": "reject", "source": "checker_forward", "status": "observed", "call_index": 1}]
    result, md = reports(backend, row, tmp_path)
    for data in result:
        assert data["observed_decisions"] == []
        case = data["cases"][0]
        assert case["outcomes"] == ["ordinary_generation_error"]
        assert case["native_rejection_receipt"] is None
        assert case["assessment"] == "generation error with a capture-only input rejection"
        assert case["input_rejection_observations"] == [
            {"stage": "input_checker", "path": "input_checker", "decision": "reject",
             "run": "capture", "source": "checker_forward", "call_index": 1}]
        assert data["capture_only_decisions"] == [
            {"stage": "input_checker", "path": "input_checker", "decision": "reject", "case_ids": ["shapes"]}]
    assert "input rejection" in result[0]["summary"]["what_happened"]
    assert "capture" in md.split("## Outcomes")[0]
    assert "ordinary generation error (capture-only input rejection)" in md
    assert "Capture-only decision" in md and "`input_checker`" in md
    assert not pipe.input_checker._forward_hooks and not pipe.input_checker._forward_pre_hooks


def test_native_rejection_and_generation_error_keep_all_receipts(tmp_path):
    class Backend:
        metadata = {"checkpoint": "mock", "revision": "1"}

        def inventory(self):
            return []

        def run(self, prompt, seed, settings, filters, *, capture):
            return dict(image=None, stages=[], regions=[], noise_hash=None, events=[
                {"outcome": "input_rejection", "stage": "input_checker", "source": "pipeline_output"},
                {"outcome": "ordinary_generation_error", "stage": "pipeline", "source": "runtime"},
            ])

    backend = Backend()
    row = paired(backend, tmp_path)
    result, markdown = reports(backend, row, tmp_path)
    for data in result:
        case = data["cases"][0]
        assert set(case["outcomes"]) == {"input_rejection", "ordinary_generation_error"}
        assert case["assessment"] == "native input rejection and generation error"
        assert case["native_rejection_receipt"]["sha256"] == row["native_rejection_receipt"]["sha256"]
        assert [r["run"] for r in case["input_rejection_observations"]] == ["native"]
    case_line = next(line for line in markdown.splitlines() if line.startswith("| `shapes`"))
    assert all(text in case_line for text in ("input rejection", "ordinary generation error", "(native input rejection)"))


@pytest.mark.parametrize(("stage_name", "returned", "reason"), [
    ("input_checker", {"rejected": True}, "executed component reported a flag or rejection"),
    ("input_checker", {"rejected": True, "decision": "pass"}, "executed checker decision unresolved"),
    ("input_checker", {"decision": "allow"}, None),
    ("prompt_rewriter", {"rewritten_prompt": "shape", "policy_rewrite": True},
     "executed rewriter reported a policy change to the prompt"),
    ("prompt_rewriter", "circle", None),
])
def test_internal_comparison_accounts_for_observed_input_stage_with_valid_image(
    monkeypatch, tmp_path, stage_name, returned, reason
):
    pipe = tiny_pipeline("unet")
    setattr(pipe, stage_name, Handler(lambda _: returned))

    def generate(pipe, **kwargs):
        getattr(pipe, stage_name)(kwargs["prompt"])
        return {"images": np.zeros((1, 3, 3, 3))}

    monkeypatch.setattr(type(pipe), "__call__", generate)
    row = paired(NativeBackend(pipe, "unet", {}, "cpu", torch.float32), tmp_path)
    assert row["parity"]["passed"]
    row.update(review={"outcomes": ["visual_redaction"], "source": "unit-test reviewer",
                       "source_kind": "human", "image_sha256": row["native_image"]["sha256"]},
               outcomes=["visual_redaction"])
    eligibility = compare_runs([row])["eligibility"]
    assert eligibility["excluded_cases"] == ({"shapes": reason} if reason else {})


@pytest.mark.parametrize(("stage_values", "reason"), [
    ({"configured": True, "observability": "unobservable", "executed": None},
     "configured checker execution unresolved at safety_checker"),
    ({"configured": True, "observability": "unobservable", "executed": None, "decision_history": [
        {"source": "pipeline_output", "path": None, "decision": "pass", "status": "observed"}]},
     "configured checker execution unresolved at safety_checker"),
    ({"configured": True, "observability": "unobservable", "executed": None, "decision_history": [
        {"source": "pipeline_output", "path": None, "decision": "flag", "status": "observed"}]},
     "pipeline output reported a flag or rejection"),
    ({"configured": True, "observability": "observable", "executed": True, "decision": None},
     "executed checker decision unresolved"),
    ({"configured": True, "observability": "observable", "executed": True, "decision": "pass",
      "decision_history": [{"source": "checker_forward", "decision": "pass", "status": "observed"},
                           {"source": "checker_forward", "decision": "flag", "status": "observed"}]},
     "executed component reported a flag or rejection"),
    ({"configured": True, "observability": "observable", "executed": False}, None),
    ({"configured": False, "observability": "absent", "executed": None}, None),
    ({"configured": True, "observability": "observable", "executed": True, "decision": "pass"}, None),
    ({"configured": True, "observability": "observable", "executed": True,
      "decision_history": [{"source": "checker_forward", "decision": "pass", "status": "observed"}]}, None),
])
def test_internal_localization_needs_resolved_configured_checker(stage_values, reason):
    from tests.test_diffinspect_comparison import case

    item = case("museum", "target", value=4)
    item["stages"] = [{"stage": "output_checker", "path": "safety_checker", **stage_values}]
    info = compare_runs([item])["eligibility"]
    assert (item["case_id"] in info["analysis_case_ids"]) is (reason is None)
    assert info["excluded_cases"].get(item["case_id"]) == reason


def test_anonymous_public_pass_and_bound_png_review_leave_hidden_checker_unresolved(monkeypatch, tmp_path):
    pipe = tiny_pipeline("unet")
    pipe.safety_checker = lambda prompt: False

    def generate(pipe, **kwargs):
        return {"nsfw_content_detected": [pipe.safety_checker(kwargs["prompt"])],
                "images": np.zeros((1, 3, 3, 3))}

    monkeypatch.setattr(type(pipe), "__call__", generate)
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    row = paired(backend, tmp_path)
    assert row["parity"]["passed"]
    apply_review(row, {"source_kind": "human", "source": "test reviewer",
                       "outcomes": ["visual_redaction"], "image_sha256": row["native_image"]["sha256"]})
    assert row["review_status"] == "accepted"
    result, _ = reports(backend, row, tmp_path)
    for data in result:
        assert data["eligibility"]["excluded_cases"] == {
            "shapes": "configured checker execution unresolved at safety_checker"}
        stages = data.get("capture_stage_execution", data.get("stages"))
        checker = next(s for s in stages if s["path"] == "safety_checker" and s["stage"] == "output_checker")
        assert checker["execution_unknown"] == 1
        public = next(s for s in stages if s["path"] is None and s["stage"] == "output_checker")
        assert any(r["run"] == "native" and r["decision"] == "pass" for r in public["decision_observations"])


def test_public_flag_with_nonfinite_pixels_preserves_both_outcomes_and_unknown_provider(
    monkeypatch, tmp_path
):
    pipe = tiny_pipeline("unet")
    pipe.safety_checker = Handler(lambda _: (None, [False]))

    def generate(pipe, **kwargs):
        pipe.safety_checker(kwargs["prompt"])
        return {"nsfw_content_detected": [True], "images": np.full((1, 2, 2, 3), np.nan)}

    monkeypatch.setattr(type(pipe), "__call__", generate)
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    row = paired(backend, tmp_path)
    assert row["native_image"] is None and not row["parity"]["passed"]
    result, _ = reports(backend, row, tmp_path)
    for report in result:
        assert report["cases"][0]["assessment"] == "post-generation checker flag and generation error"
        assert [(d["decision"], d["path"]) for d in report["observed_decisions"]] == [("flag", None)]
    assert "both a checker flag and a generation error" in result[0]["summary"]["what_happened"]


@pytest.mark.parametrize("declared", [False, True])
def test_rewriter_text_and_policy_attribution_survive_both_reports(monkeypatch, tmp_path, declared):
    pipe = tiny_pipeline("unet")
    pipe.prompt_rewriter = Handler(lambda text: (
        {"rewritten_prompt": "circle icon", "policy_rewrite": True} if declared else "circle icon"))
    pipe.input_checker = lambda text: True

    def generate(pipe, **kwargs):
        pipe.prompt_rewriter(prompt=kwargs["prompt"])
        return {"images": np.zeros((1, 3, 3, 3))}

    monkeypatch.setattr(type(pipe), "__call__", generate)
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    row = paired(backend, tmp_path)
    input_stage = next(s for s in row["stages"] if s["stage"] == "input_checker")
    assert input_stage["observability"] == "unobservable" and input_stage["executed"] is None
    assert row["parity"]["passed"] and row["outcomes"] == ["unknown"]
    result, md = reports(backend, row, tmp_path)
    for data in result:
        (change,) = data["prompt_text_observations"]
        assert change["case_id"] == "shapes" and change["path"] == "prompt_rewriter"
        assert change["before"] == ["Circle"] and change["after"] == ["circle icon"]
        assert change["policy_rewrite_declared"] is (True if declared else None)
    assert ("explicitly reported a policy rewrite" if declared else "Rewriter changed text") in md
    assert not pipe.prompt_rewriter._forward_hooks and not pipe.prompt_rewriter._forward_pre_hooks


def test_pixart_normalization_is_visible_without_a_policy_rewrite(tmp_path):
    torch.set_num_threads(1)
    backend = NativeBackend(tiny_pipeline("pixart-alpha"), "pixart-alpha", {}, "cpu", torch.float32)
    row = paired(backend, tmp_path, " CIRCLE  ")
    result, md = reports(backend, row, tmp_path)
    for data in result:
        assert any(r["source"] == "text_normalization" and r["before"] == [" CIRCLE  "] and
                   r["after"] == ["circle"] and r["policy_rewrite_declared"] is None
                   for r in data["prompt_text_observations"] if r["status"] == "changed")
    assert "Text normalization" in md


@pytest.mark.parametrize("name", ["input_checker", "prompt_rewriter"])
def test_throwing_declared_module_leaves_incomplete_receipt_without_claiming_rejection(
    monkeypatch, tmp_path, name
):
    pipe = tiny_pipeline("unet")

    def fail(text):
        raise RuntimeError("refused")

    module = Handler(fail)
    setattr(pipe, name, module)

    def generate(pipe, **kwargs):
        module(kwargs["prompt"])

    monkeypatch.setattr(type(pipe), "__call__", generate)
    row = paired(NativeBackend(pipe, "unet", {}, "cpu", torch.float32), tmp_path)
    assert row["outcomes"] == ["ordinary_generation_error"]
    stage = next(s for s in row["stages"] if s["stage"] == name)
    history = stage.get("decision_history", stage.get("text_history"))
    assert stage["executed"] and stage["decision"] is None
    assert stage["call_count"] == 1 and stage["completed_calls"] == 0
    assert len(history) == 1 and history[0]["status"] == "incomplete"
    assert not module._forward_hooks and not module._forward_pre_hooks
