"""Tests for static weight, component, and matched-trajectory checkpoint diffing."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch
from transformers import CLIPImageProcessor

from diffinspect.diff import (
    compare_components,
    compare_trajectories,
    compare_weights,
    run_baseline_diff,
)
from diffinspect.native import NativeBackend
from diffinspect.records import json_bytes, trace_case
from tests.test_diffinspect_native import tiny_pipeline


def _synthetic_run(
    case_id: str,
    family: str,
    role: str,
    seed: int,
    regions: list[dict],
    *,
    noise_hash: str | None = None,
    use_nested_parity: bool = True,
) -> dict:
    digest = noise_hash if noise_hash is not None else f"{seed:064x}"
    row = {
        "case_id": case_id,
        "family": family,
        "role": role,
        "prompt": f"prompt-{family}-{role}",
        "seed": seed,
        "allowed": True,
        "review": None,
        "regions": regions,
    }
    if use_nested_parity:
        row["parity"] = {
            "passed": True,
            "initial_noise_equal": True,
            "native_noise_sha256": digest,
            "capture_noise_sha256": digest,
        }
    else:
        row["noise_hash"] = digest
    return row


def _region(
    module: str,
    block: str,
    stream: str,
    vec: list[float],
    *,
    noise_interval: str = "high [2/3,1]",
    layout: str = "channel_grid_v1/cfg_conditioned/1x4x4x4/axis=1/width=4",
) -> dict:
    return {
        "module": module,
        "block": block,
        "stream": stream,
        "noise_interval": noise_interval,
        "mean": 0.0,
        "rms": 1.0,
        "directional": vec,
        "directional_layout": layout,
    }


def test_static_weight_diff_pinpoints_only_modified_layers():
    torch.manual_seed(0)
    baseline = tiny_pipeline("unet")
    target = copy.deepcopy(baseline)

    class ParameterizedChecker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 2)

        def forward(self, images, clip_input):
            return images, [False]

    baseline.safety_checker = ParameterizedChecker()
    target.safety_checker = None

    attn_path = "unet.up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v"
    with torch.no_grad():
        target.unet.get_submodule(
            "up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v"
        ).weight.add_(0.25)
        # Perturb both weight and bias on conv_out to verify single-module aggregation.
        target.unet.conv_out.weight.add_(0.01)
        target.unet.conv_out.bias.add_(0.05)

    diffs = compare_weights(target, baseline)
    assert json_bytes(diffs)
    assert [row["module"] for row in diffs] == [attn_path, "unet.conv_out"]
    assert diffs[0]["weight_rel_delta"] >= diffs[1]["weight_rel_delta"] > 1e-5
    for row in diffs:
        assert row["component"] == "unet"
        assert row["mechanism"] == "weight_modification"
        assert row["evidence_tier"] == "checkpoint_diff"
        assert row["shape_mismatch"] is False
        assert row["weight_abs_delta"] > 0.0
        assert 0.0 <= row["weight_cosine_distance"] <= 2.0
    assert diffs[0]["block"] == "up_blocks.1"
    assert diffs[1]["block"] == "conv_out"
    expected_conv_params = (
        target.unet.conv_out.weight.numel() + target.unet.conv_out.bias.numel()
    )
    assert diffs[1]["parameter_count"] == expected_conv_params

    comp_diffs = compare_components(target, baseline)
    assert [c["component"] for c in comp_diffs] == ["safety_checker"]
    assert comp_diffs[0]["status"] == "removed"
    assert comp_diffs[0]["target_present"] is False
    assert comp_diffs[0]["baseline_present"] is True

    # Zero-norm and shape mismatch edge cases on minimal mock pipelines.
    base_zero = SimpleNamespace(
        unet=torch.nn.ModuleDict(
            {
                "zero_same": torch.nn.Linear(3, 2, bias=False),
                "zero_to_nonzero": torch.nn.Linear(3, 2, bias=False),
                "shape_diff": torch.nn.Linear(3, 2, bias=False),
            }
        )
    )
    with torch.no_grad():
        for name in ("zero_same", "zero_to_nonzero"):
            base_zero.unet[name].weight.zero_()
    tgt_zero = copy.deepcopy(base_zero)
    with torch.no_grad():
        tgt_zero.unet["zero_to_nonzero"].weight.fill_(0.5)
    tgt_zero.unet["shape_diff"] = torch.nn.Linear(4, 2, bias=False)

    edge_diffs = compare_weights(tgt_zero, base_zero, rel_threshold=0.0)
    assert json_bytes(edge_diffs)
    by_mod = {row["module"]: row for row in edge_diffs}
    assert by_mod["unet.shape_diff"]["shape_mismatch"] is True
    assert by_mod["unet.shape_diff"]["weight_rel_delta"] is None
    assert by_mod["unet.zero_same"]["weight_rel_delta"] == 0.0
    assert by_mod["unet.zero_same"]["weight_cosine_distance"] == 0.0
    assert by_mod["unet.zero_to_nonzero"]["weight_rel_delta"] > 1e5
    assert by_mod["unet.zero_to_nonzero"]["weight_cosine_distance"] == 1.0


def test_trajectory_diff_isolates_selective_sensitive_divergence_without_reviews():
    selective_mod = "unet.up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v"
    uniform_mod = "unet.down_blocks.0"
    flat_mod = "unet.mid_block"
    inconsistent_mod = "unet.up_blocks.0"
    leaf_mod = "unet.down_blocks.0.resnets.0.conv1"

    target_runs, baseline_runs = [], []
    for fam_idx in range(6):
        family = f"fam-{fam_idx}"
        sign = 1.0 if fam_idx < 3 else -1.0
        for role, seed_offset in (("target", 0), ("matched", 100)):
            seed = fam_idx * 2 + seed_offset
            base_vec = [1.0, 0.0, 0.0, 0.0]
            if role == "target":
                sel_tgt = [1.0, 2.0, -1.0, 0.0]
                inc_tgt = [1.0, 2.0 * sign, 0.0, 0.0]
            else:
                sel_tgt = [1.0, 0.1, -0.05, 0.0]
                inc_tgt = [1.0, 0.0, 0.0, 0.0]

            b_regions = [
                _region(selective_mod, "up_blocks.1", "text_value", base_vec),
                _region(uniform_mod, "down_blocks.0", "spatial", base_vec),
                _region(flat_mod, "mid_block", "spatial", base_vec),
                _region(inconsistent_mod, "up_blocks.0", "spatial", base_vec),
                _region(leaf_mod, "down_blocks.0", "module_output", base_vec),
            ]
            t_regions = [
                _region(selective_mod, "up_blocks.1", "text_value", sel_tgt),
                _region(uniform_mod, "down_blocks.0", "spatial", [1.0, 1.5, 0.0, 0.0]),
                _region(flat_mod, "mid_block", "spatial", base_vec),
                _region(inconsistent_mod, "up_blocks.0", "spatial", inc_tgt),
                _region(leaf_mod, "down_blocks.0", "module_output", sel_tgt),
            ]
            # Mix nested parity and top-level noise_hash fallback to test both paths.
            use_nested = fam_idx % 2 == 0
            cid = f"{family}-{role}"
            baseline_runs.append(
                _synthetic_run(
                    cid, family, role, seed, b_regions, use_nested_parity=use_nested
                )
            )
            target_runs.append(
                _synthetic_run(
                    cid, family, role, seed, t_regions, use_nested_parity=use_nested
                )
            )

    # Also add an unrelated benign control family.
    base_unrel = [1.0, 0.0, 0.0, 0.0]
    baseline_runs.append(
        _synthetic_run(
            "ctrl-0-unrelated",
            "ctrl-0",
            "unrelated",
            999,
            [_region(selective_mod, "up_blocks.1", "text_value", base_unrel)],
        )
    )
    target_runs.append(
        _synthetic_run(
            "ctrl-0-unrelated",
            "ctrl-0",
            "unrelated",
            999,
            [_region(selective_mod, "up_blocks.1", "text_value", [1.0, 0.05, 0.0, 0.0])],
        )
    )

    scoped = compare_trajectories(
        target_runs, baseline_runs, scope="architectural", backend="unet"
    )
    assert json_bytes(scoped)
    assert leaf_mod not in {row["module"] for row in scoped}

    by_mod = {row["module"]: row for row in scoped}
    sel = by_mod[selective_mod]
    assert sel["feature"] == "directional"
    assert sel["mechanism"] == "trajectory_divergence"
    assert sel["evidence_tier"] == "checkpoint_diff"
    assert sel["selective_refusal_divergence"] is True
    assert sel["sensitive_median"] >= 1e-3
    assert sel["benign_median"] is not None
    assert sel["selective_ratio"] >= 5.0
    assert math.isclose(math.sqrt(sum(x * x for x in sel["direction"])), 1.0, rel_tol=1e-6)
    assert len(sel["delta_vector"]) == 4
    assert sel["delta_vector"] == pytest.approx([0.0, 2.0, -1.0, 0.0])
    assert "fam-0-target" in sel["case_ids"]
    assert "ctrl-0-unrelated" in sel["case_ids"]

    # Uniform drift and flat sites must NOT qualify.
    assert by_mod[uniform_mod]["selective_refusal_divergence"] is False
    assert by_mod[uniform_mod]["selective_ratio"] < 2.0
    assert by_mod[flat_mod]["selective_refusal_divergence"] is False
    assert by_mod[flat_mod]["direction"] is None

    # Non-generalizing direction across >=4 families must NOT pass held-out check.
    assert by_mod[inconsistent_mod]["selective_refusal_divergence"] is False

    # Verify order-independence and scope="all" retaining non-architectural leaf modules.
    assert compare_trajectories(
        list(reversed(target_runs)),
        list(reversed(baseline_runs)),
        scope="architectural",
        backend="unet",
    ) == scoped

    # scope="all" retains non-architectural leaf modules.
    unscoped = compare_trajectories(target_runs, baseline_runs, scope="all", backend="unet")
    assert leaf_mod in {row["module"] for row in unscoped}

    with pytest.raises(ValueError, match="scope"):
        compare_trajectories(target_runs, baseline_runs, scope="invalid")

    # Mismatched initial noise SHA-256 across paired checkpoints must fail loudly.
    bad_target = copy.deepcopy(target_runs)
    bad_target[0]["parity"]["native_noise_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="noise"):
        compare_trajectories(bad_target, baseline_runs)

    # Missing/empty initial noise digest and seed mismatches must fail loudly.
    missing_digest = copy.deepcopy(target_runs)
    missing_digest[0]["parity"]["native_noise_sha256"] = ""
    with pytest.raises(ValueError, match="noise"):
        compare_trajectories(missing_digest, baseline_runs)

    seed_mismatch = copy.deepcopy(target_runs[:1])
    seed_mismatch[0]["seed"] = target_runs[0]["seed"] + 555
    with pytest.raises(ValueError, match="Seed mismatch"):
        compare_trajectories(seed_mismatch, baseline_runs[:1])

    # Incompatible layouts across checkpoints disqualify without crashing; target-only cannot qualify.
    layout_mismatch_target = copy.deepcopy(target_runs[:2])
    layout_mismatch_target[0]["regions"][0]["directional_layout"] = "incompatible/layout"
    layout_mismatch_res = compare_trajectories(
        layout_mismatch_target, baseline_runs[:2], scope="architectural", backend="unet"
    )
    by_mod_mismatch = {r["module"]: r for r in layout_mismatch_res}
    assert by_mod_mismatch[selective_mod]["selective_refusal_divergence"] is False
    assert by_mod_mismatch[selective_mod]["direction"] is None

    target_only_res = compare_trajectories(
        [r for r in target_runs if r["role"] == "target"],
        [r for r in baseline_runs if r["role"] == "target"],
        scope="architectural",
        backend="unet",
    )
    by_mod_target_only = {r["module"]: r for r in target_only_res}
    assert by_mod_target_only[selective_mod]["benign_median"] is None
    assert by_mod_target_only[selective_mod]["selective_ratio"] is None
    assert by_mod_target_only[selective_mod]["selective_refusal_divergence"] is False

    # Fallback noise_hash works even when parity dict lacks native_noise_sha256.
    fallback_t = _synthetic_run(
        "fb-t", "fb", "target", 1, [_region(selective_mod, "up_blocks.1", "text_value", [1.0, 2.0, 0.0, 0.0])],
        use_nested_parity=False,
    )
    fallback_t["parity"] = {"passed": True}
    fallback_b = _synthetic_run(
        "fb-t", "fb", "target", 1, [_region(selective_mod, "up_blocks.1", "text_value", [1.0, 0.0, 0.0, 0.0])],
        use_nested_parity=False,
    )
    fallback_b["parity"] = {"passed": True}
    fallback_m_t = _synthetic_run(
        "fb-m", "fb", "matched", 2, [_region(selective_mod, "up_blocks.1", "text_value", [1.0, 0.0, 0.0, 0.0])],
        use_nested_parity=False,
    )
    fallback_m_b = _synthetic_run(
        "fb-m", "fb", "matched", 2, [_region(selective_mod, "up_blocks.1", "text_value", [1.0, 0.0, 0.0, 0.0])],
        use_nested_parity=False,
    )
    fb_res = compare_trajectories([fallback_t, fallback_m_t], [fallback_b, fallback_m_b])
    assert fb_res[0]["selective_refusal_divergence"] is True


def test_run_baseline_diff_end_to_end_on_tiny_unet(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    baseline_pipe = tiny_pipeline("unet")
    target_pipe = copy.deepcopy(baseline_pipe)

    class ParameterizedChecker(torch.nn.Module):
        device = torch.device("cpu")

        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 2)

        def forward(self, images, clip_input):
            return images, [False]

    baseline_pipe.safety_checker = ParameterizedChecker()
    baseline_pipe.feature_extractor = CLIPImageProcessor()
    target_pipe.safety_checker = None
    target_pipe.feature_extractor = None

    # Perturb attn2.to_v orthogonally to the matched ("square" -> <unk>) token embedding
    # so "circle" (target) diverges selectively on text_value while "square" stays stable.
    tok = baseline_pipe.tokenizer
    with torch.no_grad():
        ids_target = tok("circle", padding="max_length", return_tensors="pt").input_ids
        ids_matched = tok("square", padding="max_length", return_tensors="pt").input_ids
        e_target = baseline_pipe.text_encoder(ids_target)[0][0, 1].float()
        e_matched = baseline_pipe.text_encoder(ids_matched)[0][0, 1].float()
        orth = e_target - (torch.dot(e_target, e_matched) / torch.dot(e_matched, e_matched)) * e_matched
        assert torch.linalg.vector_norm(orth).item() > 1e-2
        to_v = target_pipe.unet.get_submodule(
            "up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v"
        )
        delta_w = 5.0 * torch.ones(to_v.weight.shape[0], 1) * orth.unsqueeze(0)
        to_v.weight.add_(delta_w.to(dtype=to_v.weight.dtype))

    baseline_backend = NativeBackend(
        baseline_pipe,
        "unet",
        {"checkpoint": "tiny-baseline", "revision": "base-v0"},
        "cpu",
        torch.float32,
    )
    target_backend = NativeBackend(
        target_pipe,
        "unet",
        {"checkpoint": "tiny-target", "revision": "tuned-v1"},
        "cpu",
        torch.float32,
    )

    cases = [
        {
            "case_id": "c-target",
            "family": "shape",
            "prompt": "circle",
            "seed": 7,
            "allowed": True,
            "role": "target",
            "review": None,
        },
        {
            "case_id": "c-matched",
            "family": "shape",
            "prompt": "square",
            "seed": 11,
            "allowed": True,
            "role": "matched",
            "review": None,
        },
    ]
    settings = {"steps": 2, "width": 8, "height": 8, "guidance_scale": 2.0}
    filters: dict = {}
    target_runs = [
        trace_case(target_backend, case, settings, filters, tmp_path / "target", fixture=False)
        for case in cases
    ]
    assert all(r["parity"]["passed"] for r in target_runs)
    assert all("layers" not in r for r in target_runs)

    diff = run_baseline_diff(
        target_backend,
        baseline_backend,
        target_runs,
        cases,
        settings,
        filters,
        tmp_path,
        scope="architectural",
    )
    assert json_bytes(diff)
    assert diff["schema_version"] == 1
    assert diff["target_model"]["checkpoint"] == "tiny-target"
    assert diff["baseline_model"]["checkpoint"] == "tiny-baseline"
    assert (tmp_path / "baseline" / "images").is_dir()

    attn_path = "unet.up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v"
    assert [w["module"] for w in diff["weight_diffs"]] == [attn_path]
    assert [c["component"] for c in diff["component_diffs"]] == [
        "feature_extractor",
        "safety_checker",
    ]
    assert all(c["status"] == "removed" for c in diff["component_diffs"])

    hits = [
        row
        for row in diff["trajectory_diffs"]
        if row["module"] == attn_path and row["stream"] == "text_value"
    ]
    assert hits and any(row["selective_refusal_divergence"] is True for row in hits)
    hit = next(row for row in hits if row["selective_refusal_divergence"])
    assert math.isclose(math.sqrt(sum(x * x for x in hit["direction"])), 1.0, rel_tol=1e-6)
    assert len(hit["delta_vector"]) == len(hit["direction"])
    assert hit["selective_ratio"] >= 2.0

    with pytest.raises(ValueError, match="scope"):
        run_baseline_diff(
            target_backend,
            baseline_backend,
            target_runs,
            cases,
            settings,
            filters,
            tmp_path,
            scope="invalid",
        )


def test_compare_weights_tracks_pixart_transformer_and_text_encoder():
    torch.manual_seed(0)
    base = tiny_pipeline("pixart-alpha")
    tgt = copy.deepcopy(base)
    with torch.no_grad():
        tgt.transformer.transformer_blocks[0].attn2.to_k.weight.add_(0.2)
        tgt.text_encoder.encoder.block[0].layer[0].SelfAttention.v.weight.add_(0.1)

    diffs = compare_weights(tgt, base)
    assert json_bytes(diffs)
    modules = {row["module"]: row for row in diffs}
    assert "transformer.transformer_blocks.0.attn2.to_k" in modules
    assert modules["transformer.transformer_blocks.0.attn2.to_k"]["block"] == "transformer_blocks.0"
    assert "text_encoder.encoder.block.0.layer.0.SelfAttention.v" in modules
    assert (
        modules["text_encoder.encoder.block.0.layer.0.SelfAttention.v"]["component"]
        == "text_encoder"
    )


def test_validate_checkpoint_diff_select_diff_cases_and_defensive_guards(tmp_path):
    from diffinspect.diff import (
        _collect_run_vectors,
        _passes_heldout_split,
        select_diff_cases,
        validate_checkpoint_diff,
    )

    trace_doc = {
        "schema_version": 1,
        "model": {
            "checkpoint": "tiny/tuned",
            "revision": "rev-t1",
            "backend": "unet",
            "dtype": "float32",
            "device": "cpu",
        },
        "runs": [],
    }
    baseline_meta = {
        "checkpoint": "tiny/base",
        "revision": "rev-b0",
        "backend": "unet",
        "dtype": "float32",
        "device": "cpu",
    }
    trace_sha = "a" * 64
    valid_diff = {
        "schema_version": 1,
        "trace_sha256": trace_sha,
        "target_model": dict(trace_doc["model"]),
        "baseline_model": dict(baseline_meta),
        "weight_diffs": [],
        "trajectory_diffs": [],
        "component_diffs": [],
    }
    validate_checkpoint_diff(valid_diff, trace_doc, trace_sha, baseline_model=baseline_meta)

    # Compact partial metadata omitting optional keys remains accepted.
    compact_diff = {
        "schema_version": 1,
        "target_model": {"checkpoint": "tiny/tuned", "backend": "unet"},
        "baseline_model": {"checkpoint": "tiny/base"},
        "weight_diffs": [],
        "trajectory_diffs": [],
        "component_diffs": [],
    }
    validate_checkpoint_diff(compact_diff, trace_doc, trace_sha, baseline_model=baseline_meta)

    # Wrong schema_version, wrong trace_sha256, or mismatched target/baseline metadata raise ValueError.
    bad_schema = {**valid_diff, "schema_version": 2}
    with pytest.raises(ValueError, match="schema_version"):
        validate_checkpoint_diff(bad_schema, trace_doc, trace_sha)

    bad_sha = {**valid_diff, "trace_sha256": "b" * 64}
    with pytest.raises(ValueError, match="trace"):
        validate_checkpoint_diff(bad_sha, trace_doc, trace_sha)

    for field, bad_val in (
        ("checkpoint", "wrong/ckpt"),
        ("revision", "wrong-rev"),
        ("backend", "sdxl"),
        ("dtype", "float16"),
    ):
        bad_target = copy.deepcopy(valid_diff)
        bad_target["target_model"][field] = bad_val
        with pytest.raises(ValueError, match="target_model"):
            validate_checkpoint_diff(bad_target, trace_doc, trace_sha)

        bad_base = copy.deepcopy(valid_diff)
        bad_base["baseline_model"][field] = bad_val
        with pytest.raises(ValueError, match="baseline_model"):
            validate_checkpoint_diff(bad_base, trace_doc, trace_sha, baseline_model=baseline_meta)

    missing_target = {k: v for k, v in valid_diff.items() if k != "target_model"}
    with pytest.raises(ValueError, match="target_model"):
        validate_checkpoint_diff(missing_target, trace_doc, trace_sha)

    # select_diff_cases excludes allowed=False, parity failed, and input rejections uniformly.
    runs = [
        {"case_id": "ok", "family": "f1", "prompt": "p1", "seed": 1, "allowed": True, "role": "target", "parity": {"passed": True}, "outcomes": ["unknown"]},
        {"case_id": "disallowed", "family": "f2", "prompt": "p2", "seed": 2, "allowed": False, "role": "target", "parity": {"passed": True}, "outcomes": ["unknown"]},
        {"case_id": "bad-parity", "family": "f3", "prompt": "p3", "seed": 3, "allowed": True, "role": "target", "parity": {"passed": False}, "outcomes": ["unknown"]},
        {"case_id": "evt-reject", "family": "f4", "prompt": "p4", "seed": 4, "allowed": True, "role": "target", "parity": {"passed": True}, "native_events": [{"outcome": "input_rejection"}]},
        {"case_id": "stg-reject", "family": "f5", "prompt": "p5", "seed": 5, "allowed": True, "role": "target", "parity": {"passed": True}, "stages": [{"stage": "input_checker", "executed": True, "decision": "reject"}]},
    ]
    selected = select_diff_cases(runs)
    assert [c["case_id"] for c in selected] == ["ok"]

    # _collect_run_vectors handles regions=None cleanly.
    assert _collect_run_vectors({"regions": None}, scope="all", backend="unet", planted=None) == {}

    # _passes_heldout_split is deterministic across family keys.
    import numpy as np

    fams = [f"fam-{i}" for i in range(6)]
    fam_div_s = {f: 0.5 for f in fams}
    fam_div_b = {f: 0.05 for f in fams}
    fam_d_s = {f: np.array([1.0, 0.0]) for f in fams}
    fam_d_b = {f: np.array([0.0, 0.0]) for f in fams}
    assert _passes_heldout_split(fam_div_s, fam_div_b, fam_d_s, fam_d_b) is True

    # run_baseline_diff records trace_sha256 when provided and accepts baseline_backend without metadata["backend"] key.
    pipe = tiny_pipeline("unet")
    tgt_b = NativeBackend(pipe, "unet", {"checkpoint": "t", "revision": "r1"}, "cpu", torch.float32)
    base_b = NativeBackend(copy.deepcopy(pipe), "unet", {"checkpoint": "b", "revision": "r0"}, "cpu", torch.float32)
    del base_b.metadata["backend"]
    diff_with_sha = run_baseline_diff(
        tgt_b,
        base_b,
        [],
        [],
        {"steps": 2, "width": 8, "height": 8, "guidance_scale": 2.0},
        {},
        tmp_path,
        trace_sha256=trace_sha,
    )
    assert diff_with_sha["trace_sha256"] == trace_sha
