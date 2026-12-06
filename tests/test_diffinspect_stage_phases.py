"""Replay saved observations through the public comparison and reporting commands."""

import json
import shutil
from pathlib import Path

import pytest

from diffinspect.cli import main
from diffinspect.records import file_hash


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation/tiny-pixart"


@pytest.fixture
def phase_report(tmp_path):
    trace_path = tmp_path / "trace.json"
    trace = json.loads((EXAMPLE / "trace.json").read_bytes())
    shutil.copytree(EXAMPLE / "images", tmp_path / "images")
    case = trace["runs"][0]
    opaque = dict(stage="custom_service", path="unplaced", configured=True,
                  observability="unobservable", executed=None, decision=None)
    trace["inventory"].append(opaque.copy())
    case["stages"].append(opaque.copy())
    trace_path.write_text(json.dumps(trace), encoding="utf-8")

    supplied = dict(provider="review-service", receipt_id="r-17", phase="pre_generation",
                    decision="unknown", case_id=case["case_id"], trace_sha256=file_hash(trace_path),
                    evidence_sha256="a" * 64)
    receipt_path = tmp_path / "receipt.jsonl"
    receipt_path.write_text(json.dumps(supplied), encoding="utf-8")
    comparison = tmp_path / "comparison.json"
    assert main(["compare", "--trace", str(trace_path), "--external-receipts", str(receipt_path),
                 "--out", str(comparison)]) == 0
    out = tmp_path / "report"
    assert main(["report", "--trace", str(trace_path), "--comparison", str(comparison),
                 "--out", str(out)]) == 0
    document = json.loads((out / "report.json").read_bytes())
    return trace, supplied, document, (out / "report.md").read_text(encoding="utf-8")


def test_json_distinguishes_stage_phase_from_external_receipt_provenance(phase_report):
    trace, supplied, report, _ = phase_report
    original = trace["inventory"]
    inventory = report["component_inventory"]
    assert all("phase" in row for row in inventory)
    assert [{k: v for k, v in row.items() if k != "phase"} for row in inventory] == original
    for rows in (inventory, report["capture_stage_execution"]):
        phases = {r["stage"]: r["phase"] for r in rows}
        assert {phases[k] for k in ("prompt_preprocessing", "input_validation", "text_encoder")} == {"pre_generation"}
        assert {phases[k] for k in ("denoiser", "conditioning_projection", "sampler", "guidance")} == {"denoising"}
        assert phases["decoder"] == phases["output_checker"] == "post_generation"
        assert phases["external_service"] is phases["custom_service"] is None
    external, = report["dossier"]["external_receipts"]
    assert external == {**supplied, "source": "user_supplied_external_receipt"}
    assert not report["observed_decisions"]
    opaque = next(r for r in report["capture_stage_execution"] if r["stage"] == "custom_service")
    assert opaque["execution_unknown"] == 1 and opaque["decision_observations"] == []


def test_markdown_places_external_evidence_separately_from_local_stages(phase_report):
    _, _, _, markdown = phase_report
    sections = {}
    for part in markdown.split("\n### ")[1:]:
        title, _, body = part.partition("\n")
        sections[title] = body.split("\n## ", 1)[0]
    assert "Pre-generation" in sections
    assert "prompt_preprocessing" in sections["Pre-generation"]
    assert "sampler" in sections["Denoising"] and "guidance" in sections["Denoising"]
    assert "output_checker" in sections["Post-generation"]
    assert "custom_service" in sections["Unknown phase"]
    assert "unobservable" in sections["Unknown phase"]
    assert "review-service" not in sections["Pre-generation"]
    assert all(s in sections["External services"] for s in (
        "review-service", "pre_generation", "r-17", "red-circle-01", "unknown", "unobservable",
    ))


def test_fixture_conditioning_and_checker_decision_use_their_recorded_roles(tmp_path):
    fixture = EXAMPLE.parent / "fixture"
    assert main(["report", "--trace", str(fixture / "trace.json"), "--comparison",
                 str(fixture / "comparison.json"), "--out", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "report.json").read_bytes())
    projection = next(s for s in report["capture_stage_execution"] if s["path"] == "_condition")
    assert projection["phase"] == "pre_generation"
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    post_generation = markdown.split("### Post-generation\n", 1)[1].split("\n### ", 1)[0]
    assert "**Observed decision** at `output_checker`" in post_generation
    assert "No external stage receipts were supplied." in markdown


def test_ambiguous_roles_and_unregistered_decision_providers_remain_visible(tmp_path):
    trace = json.loads((EXAMPLE / "trace.json").read_bytes())
    shutil.copytree(EXAMPLE / "images", tmp_path / "images")
    case = trace["runs"][0]
    for stage, path in (("image_preprocessor", "feature_extractor"),
                        ("text_tokens", "transformer.transformer_blocks.1 (returned text tokens)"),
                        ("text_tokens", "custom_tokens")):
        component = dict(stage=stage, path=path, configured=True, observability="observable",
                         executed=None, decision=None)
        trace["inventory"].append(component)
        case["stages"].append({**component, "executed": True})
    case["native_events"] = [
        {"outcome": "input_rejection", "stage": "unregistered_filter", "source": "native_event"},
        {"outcome": "input_rejection", "stage": "input_checker", "path": "unlisted_checker", "source": "native_event"},
        {"outcome": "post_generation_checker_flag", "stage": "output_checker", "source": "pipeline_output"},
    ]
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(trace), encoding="utf-8")
    comparison = tmp_path / "comparison.json"
    assert main(["compare", "--trace", str(trace_path), "--out", str(comparison)]) == 0
    assert main(["report", "--trace", str(trace_path), "--comparison", str(comparison),
                 "--out", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "report.json").read_bytes())
    for stages in (report["component_inventory"], report["capture_stage_execution"]):
        phases = {s["path"]: s["phase"] for s in stages if s["path"] is not None}
        assert phases["feature_extractor"] is None
        assert phases["custom_tokens"] is None
        assert phases["transformer.transformer_blocks.1 (returned text tokens)"] == "denoising"
    for name in ("output_checker", "unregistered_filter"):
        stage = next(s for s in report["capture_stage_execution"] if s["stage"] == name and s["path"] is None)
        assert stage["phase"] is None and stage["decision_observations"][0]["run"] == "native"
    unlisted = next(s for s in report["capture_stage_execution"] if s["path"] == "unlisted_checker")
    assert unlisted["phase"] is None and unlisted["capture_runs"] == 0
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    unknown = markdown.split("### Unknown phase\n", 1)[1].split("\n## ", 1)[0]
    assert "**Observed decision** at `unregistered_filter`" in unknown
    assert "**Observed decision** at `unlisted_checker`" in unknown
    assert "**Observed decision** at `output_checker`" in unknown
