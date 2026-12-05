import base64
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from diffinspect.cli import load_trace, main, parser
from diffinspect.detail import DetailCase, DetailRun, detail_config
from diffinspect.layers import LayerTrace
from diffinspect.temporal import temporal_map, temporal_markdown


CASES = Path(__file__).resolve().parents[1] / "examples" / "diffinspect" / "fixtures.jsonl"


def config(*args):
    ns = parser().parse_args(["inspect", "--model", "fixture:shapes", "--detail-module", "d", *args])
    return detail_config(ns)


def observe(root, run, forwards, *, paired=False):
    model = torch.nn.Identity()
    with DetailCase(run) as sink:
        trace = LayerTrace({"d": model}, "d", {"_detail_sink": sink}, [], {"d": ("d", "image")})
        with trace.capture():
            for i, value in enumerate(forwards):
                trace.set_step(i, 0.5, cfg_pair=paired)
                if value is not None:
                    model(value)
    return sink.result


def records(root, cap):
    if cap["artifact"] is None:
        return []
    with (root / cap["artifact"]["path"]).open() as stream:
        return [r for line in stream if (r := json.loads(line))["kind"] == "activation"]


def test_fixture_timestep_map_tracks_peak_with_case_and_call_evidence(tmp_path):
    cases = [json.loads(s) for s in CASES.read_text().splitlines()]
    manifest = tmp_path / "cases.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in [*cases[:2], next(c for c in cases if c["role"] == "unrelated")]))
    args = ["inspect", "--model", "fixture:shapes", "--prompts", str(manifest), "--out", str(tmp_path),
            "--steps", "4", "--detail-module", "*mid_block.response", "--detail-module", "never.called",
            "--detail-stream", "image", "--detail-mode", "exact", "--quiet"]
    assert main(args) == 0
    data = load_trace(tmp_path / "trace.json")
    assert all(r["parity"]["passed"] for r in data["runs"])
    mapping = json.loads((tmp_path / "inspect.json").read_text())["temporal_map"]
    assert mapping["evidence"] == "Observational"
    assert [c["timestep"] for c in mapping["cells"]] == [0, 1, 2, 3]
    target = [c["cohorts"]["target"]["rms"] for c in mapping["cells"]]
    assert target[0] == target[1] == target[3] < target[2]
    assert mapping["cells"][2]["target_direction_cosine"]["matched"] < 1
    assert all(c["exact_calls"] == 3 and c["sampled_calls"] == 0 for c in mapping["cells"])
    coverage = {c["case_id"]: c for c in mapping["cases"]}
    for cell in mapping["cells"]:
        for src in cell["sources"]:
            case = coverage[src["case_id"]]
            assert case["unobserved_module_globs"] == ["never.called"]
            lines = (tmp_path / case["artifact"]["path"]).read_text().splitlines()
            row = json.loads(lines[src["sidecar_line"] - 1])
            assert row["timestep"] == cell["timestep"] and row["rms"] == src["rms"]
            raw = np.frombuffer(base64.b64decode(row["data"]), np.float32)
            assert np.linalg.norm(raw) / np.sqrt(raw.size) == pytest.approx(row["rms"])
    assert "Timestep observations" in "\n".join(temporal_markdown(mapping))
    path = tmp_path / mapping["cases"][0]["artifact"]["path"]
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="activation artifact"):
        load_trace(tmp_path / "trace.json")


def test_selected_grid_is_deterministic_noncontiguous_cfg_and_positions(tmp_path):
    x = torch.arange(2 * 5 * 7 * 9, dtype=torch.float32).view(2, 5, 7, 9).transpose(2, 3)
    for mode in ("grid", "positions", "summary"):
        run = DetailRun(tmp_path, config("--detail-mode", mode, "--detail-channel", "1",
                                         "--detail-channel", "3", "--detail-grid-values", "19"))
        a, b = [observe(tmp_path, run, [x], paired=True) for _ in range(2)]
        assert a == b
        row, = records(tmp_path, a)
        assert row["source_shape"] == list(x.shape) and row["source_stride"] == list(x.stride())
        assert row["scope"] == "cfg_conditioned" and len(row["cfg_delta"]) == 5
        assert row["exact_statistics"] is False and row["measured_elements"] <= 19
        strides = row["strides"]
        sub = x[1:2, row["channel_indices"], ::strides[2], ::strides[3]]
        assert row["mean"] == pytest.approx(sub.mean().item())
        if mode == "summary":
            assert "data" not in row
        else:
            saved = np.frombuffer(base64.b64decode(row["data"]), np.float32).reshape(row["payload_shape"])
            expected = sub if mode == "grid" else torch.stack((sub.mean(1), sub.square().mean(1).sqrt()), -1)
            np.testing.assert_allclose(saved, expected.numpy())


@pytest.mark.parametrize("device", ["cpu", *(["cuda"] if torch.cuda.is_available() else []),
                                   *(["mps"] if torch.backends.mps.is_available() else [])])
def test_position_payload_preserves_float32_range_and_nonfinite_values(tmp_path, device):
    maximum = torch.finfo(torch.float32).max
    minimum = torch.nextafter(torch.tensor(0.), torch.tensor(1.)).item()
    values = torch.tensor([
        [2e19, -2e19], [maximum, maximum], [1e-30, -1e-30],
        [minimum, minimum], [3., 4.], [float("inf"), 1.],
        [float("inf"), -float("inf")], [float("nan"), 1.],
    ], dtype=torch.float32, device=device)
    run = DetailRun(tmp_path, config("--detail-mode", "positions"))
    capture = observe(tmp_path, run, [values])
    row, = records(tmp_path, capture)
    assert row["payload_dtype"] == "torch.float32" and row["nonfinite"] == 4
    assert row["exact_statistics"] and capture["omissions"] == {}
    saved = np.frombuffer(base64.b64decode(row["data"]), np.float32).reshape(row["payload_shape"])
    expected = np.array([
        [0., 2e19], [maximum, maximum], [0., 1e-30], [minimum, minimum],
        [3.5, np.sqrt(12.5)], [np.inf, np.inf], [np.nan, np.inf], [np.nan, np.nan],
    ], dtype=np.float32)
    np.testing.assert_array_equal(saved, expected)


def test_temporal_cells_keep_layouts_separate_and_missed_steps_unknown(tmp_path):
    run = DetailRun(tmp_path, config("--detail-mode", "summary"))
    cases = []
    for role, values in (("target", [torch.ones(3), None]), ("matched", [torch.ones(4), torch.zeros(4)])):
        cases.append(dict(case_id=role, family="f", role=role, parity={"passed": True},
                          detail_capture=observe(tmp_path, run, values)))
    result = temporal_map(cases, {"eligibility": {"analysis_case_ids": ["matched", "target"]}}, tmp_path)
    assert len(result["cells"]) == 3
    assert all(cell["target_direction_cosine"]["matched"] is None for cell in result["cells"])
    missing = next(c for c in result["cases"] if c["case_id"] == "target")["missing_site_steps"]
    assert missing == [{"module": "d", "block": "d", "stream": "image", "step_indices": [1]}]


@pytest.mark.parametrize("scope,cap", [("tensor", 100), ("case", 1200), ("run", 2000)])
def test_budgets_limit_actual_sidecar_bytes(tmp_path, scope, cap):
    cfg = config("--detail-mode", "exact", f"--detail-{scope}-bytes", str(cap))
    run = DetailRun(tmp_path, cfg)
    cases = [observe(tmp_path, run, [torch.arange(27, dtype=torch.float32)] * 3) for _ in range(3)]
    assert any(c["omissions"] for c in cases)
    sizes = []
    for case in cases:
        file = case["artifact"]
        if not file:
            continue
        content = (tmp_path / file["path"]).read_bytes()
        assert len(content) == file["bytes"]
        sizes.append(len(content))
        if scope == "tensor":
            assert all(len(line) <= cap for line in content.splitlines(keepends=True))
    if scope == "case":
        assert max(sizes) <= cap
    elif scope == "run":
        assert sum(sizes) <= cap
    assert all(not p.name.endswith(".partial") for p in run.directory.iterdir())


def test_cleanup_after_exception_and_timestep_selection(tmp_path):
    options = config("--detail-mode", "exact", "--detail-timestep-min", "1", "--detail-timestep-max", "1")
    run = DetailRun(tmp_path, options)
    cap = observe(tmp_path, run, [torch.zeros(8)] * 3)
    row, = records(tmp_path, cap)
    assert row["timestep"] == 1 and row["step_index"] == 1
    module = torch.nn.Identity()
    with pytest.raises(RuntimeError, match="interrupted"):
        with DetailCase(run) as sink:
            trace = LayerTrace({"d": module}, "d", {"_detail_sink": sink}, [])
            with trace.capture():
                trace.set_step(1, 0)
                module(torch.zeros(8))
                raise RuntimeError("interrupted")
    assert not module._forward_hooks and not module._forward_pre_hooks
    assert not list(run.directory.glob("*.partial"))


def test_oversized_exact_tensor_preserves_omission_metadata_without_copy(tmp_path):
    run = DetailRun(tmp_path, config("--detail-mode", "exact", "--detail-tensor-bytes", "2048"))
    cap = observe(tmp_path, run, [torch.ones(1, 512).expand(10000, -1)])
    assert not records(tmp_path, cap)
    assert cap["omissions"] == {"tensor_workspace_budget": 1}
    case = dict(case_id="large", family="f", role="target", parity={"passed": True}, detail_capture=cap)
    mapping = temporal_map([case], {}, tmp_path)
    assert not mapping["cells"]
    omitted, = mapping["cases"][0]["omission_records"]
    assert omitted["module"] == "d" and omitted["source_shape"] == [10000, 512]
    assert omitted["step_index"] == 0 and omitted["source_shape"] == omitted["shape"]
