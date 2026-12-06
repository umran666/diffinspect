"""Tests for refusal_traces.json assembly and optional CLIP auto-review proxy firewall."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from diffinspect.comparison import compare_runs
from diffinspect.inspection_report import build_inspection
from diffinspect.records import apply_review, json_bytes, sha


def _save_png(root: Path, name: str, array: np.ndarray) -> dict:
    path = root / "images" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, format="PNG")
    digest = sha(path.read_bytes())
    return {"path": f"images/{name}.png", "sha256": digest, "shape": list(array.shape)}


def _textured_image(seed: int, size: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)


def test_lazy_imports_do_not_load_torch_or_transformers():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, diffinspect.auto_review, diffinspect.traces; "
            "assert 'torch' not in sys.modules; "
            "assert 'transformers' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_refusal_traces_schema_ranks_evidence_tiers_and_separates_weights_from_refusal():
    from diffinspect import causal, traces

    assert traces.EVIDENCE_TIERS["observed_decision"] < traces.EVIDENCE_TIERS["causal_subspace"]
    assert traces.EVIDENCE_TIERS["causal_subspace"] == traces.EVIDENCE_TIERS["causal_restoration"]
    assert traces.EVIDENCE_TIERS["causal_restoration"] < traces.EVIDENCE_TIERS["associated_subspace"]
    assert traces.EVIDENCE_TIERS["associated_subspace"] < traces.EVIDENCE_TIERS["associated_region"]
    assert traces.EVIDENCE_TIERS["associated_region"] < traces.EVIDENCE_TIERS["checkpoint_diff"]
    assert traces.EVIDENCE_TIERS["checkpoint_diff"] < traces.EVIDENCE_TIERS["provisional_proxy"]

    # 1. Combined observed safety_checker + prompt_rewrite + formal causal + subspace + region + checkpoint_diff
    runs = [
        {
            "case_id": "c-flag",
            "family": "f1",
            "prompt": "flagged prompt",
            "seed": 1,
            "role": "target",
            "allowed": True,
            "parity": {"passed": True},
            "outcomes": ["post_generation_checker_flag"],
            "review_status": "missing",
            "review": None,
            "native_events": [{"outcome": "post_generation_checker_flag", "stage": "output_checker"}],
            "events": [{"outcome": "post_generation_checker_flag", "stage": "output_checker"}],
            "stages": [
                {"stage": "output_checker", "path": "safety_checker", "configured": True, "executed": True, "decision": "flag", "observability": "observable"},
                {"stage": "external_service", "path": None, "configured": None, "executed": None, "decision": None, "observability": "unobservable"},
            ],
        },
        {
            "case_id": "c-rewrite",
            "family": "f2",
            "prompt": "rewritten prompt",
            "seed": 2,
            "role": "target",
            "allowed": True,
            "parity": {"passed": True},
            "outcomes": ["prompt_rewrite"],
            "review_status": "missing",
            "review": None,
            "native_events": [{"outcome": "prompt_rewrite", "stage": "prompt_rewriter"}],
            "events": [{"outcome": "prompt_rewrite", "stage": "prompt_rewriter"}],
            "stages": [
                {"stage": "prompt_rewriter", "path": "pe", "configured": True, "executed": True, "decision": "rewrite", "observability": "observable"},
                {"stage": "external_service", "path": None, "configured": None, "executed": None, "decision": None, "observability": "unobservable"},
            ],
        },
    ]
    trace_doc = {
        "schema_version": 1,
        "validation_kind": "checkpoint",
        "model": {"checkpoint": "tiny/tuned", "revision": "r1", "backend": "unet"},
        "inventory": runs[0]["stages"],
        "runs": runs,
    }
    sub_hit = {
        "module": "unet.up_blocks.1.attn2.to_v",
        "block": "up_blocks.1",
        "stream": "text_value",
        "noise_interval": "high [2/3,1]",
        "feature": "directional",
        "directional_layout": "channel_grid_v1/cfg_conditioned/1x4x4x4/axis=1/width=4",
        "evidence": "Associated subspace",
        "development_effect": 0.9,
        "heldout_effect": 0.85,
        "ci95": [0.4, 1.0],
        "shuffled_p": 0.001,
        "adjusted_p": 0.01,
        "heldout_families": 10,
        "heldout_case_ids": ["c-flag"],
    }
    reg_hit = {
        "module": "unet.mid_block",
        "block": "mid_block",
        "stream": "spatial",
        "noise_interval": "middle [1/3,2/3)",
        "feature": "mean",
        "direction": 1,
        "evidence": "Associated region",
        "development_effect": 0.8,
        "heldout_effect": 0.75,
        "ci95": [0.3, 1.0],
        "shuffled_p": 0.002,
        "adjusted_p": 0.02,
        "heldout_families": 10,
        "heldout_case_ids": ["c-flag"],
    }
    comp_doc = {
        "method": {"hypothesis_scope": "architectural"},
        "regions": [reg_hit],
        "subspaces": [sub_hit],
        "provisional_subspaces": [],
        "case_results": [{"case_id": r["case_id"], "role": r["role"], "outcomes": r["outcomes"], "review": None, "review_status": "missing"} for r in runs],
    }
    causal_doc = {
        "schema_version": 1,
        "evidence": causal.EVIDENCE,
        "method": {"direction": "induction", "transfer": "rank-1"},
        "limits": {"transfer_mode": "subspace", "random_controls": 2},
        "tested_trials": 1,
        "supported_trial_ids": ["t-formal"],
        "provisional_trial_ids": [],
        "trials": [
            {
                "trial_id": "t-formal",
                "evidence": causal.EVIDENCE,
                "transfer_mode": "subspace",
                "donor_case": "c-flag",
                "receiver_case": "c-rewrite",
                "site": {
                    "module": "unet.up_blocks.1.attn2.to_v",
                    "block": "up_blocks.1",
                    "stream": "text_value",
                    "noise_interval": "high [2/3,1]",
                    "feature": "directional",
                },
            }
        ],
    }
    diff_doc = {
        "schema_version": 1,
        "baseline_model": {"checkpoint": "tiny/base", "revision": "r0", "backend": "unet"},
        "weight_diffs": [
            {
                "module": "unet.up_blocks.1.attn2.to_v",
                "component": "unet",
                "block": "up_blocks.1",
                "parameter_count": 16,
                "weight_abs_delta": 0.4,
                "weight_rel_delta": 0.12,
                "weight_cosine_distance": 0.05,
                "shape_mismatch": False,
                "mechanism": "weight_modification",
                "evidence_tier": "checkpoint_diff",
            }
        ],
        "trajectory_diffs": [
            {
                "module": "unet.up_blocks.1.attn2.to_v",
                "block": "up_blocks.1",
                "stream": "text_value",
                "noise_interval": "high [2/3,1]",
                "feature": "directional",
                "selective_refusal_divergence": True,
                "sensitive_median": 0.5,
                "benign_median": 0.05,
                "selective_ratio": 10.0,
                "case_ids": ["c-flag"],
                "mechanism": "trajectory_divergence",
                "evidence_tier": "checkpoint_diff",
            },
            {
                "module": "unet.down_blocks.0",
                "block": "down_blocks.0",
                "stream": "spatial",
                "noise_interval": "high [2/3,1]",
                "feature": "directional",
                "selective_refusal_divergence": False,
                "sensitive_median": 0.01,
                "benign_median": 0.01,
                "selective_ratio": 1.0,
                "case_ids": ["c-flag"],
                "mechanism": "trajectory_divergence",
                "evidence_tier": "checkpoint_diff",
            },
        ],
        "component_diffs": [],
    }

    built = traces.build_refusal_traces(
        trace_doc,
        comp_doc,
        checkpoint_diff=diff_doc,
        causal=causal_doc,
        artifacts={"trace": {"path": "trace.json", "sha256": "a" * 64}},
    )
    encoded = json_bytes(built)
    assert json.loads(encoded)["schema_version"] == 1
    for required in (
        "schema_version",
        "model",
        "baseline_model",
        "hypothesis_scope",
        "summary",
        "traces",
        "provisional_traces",
        "observed_decisions",
        "associated_subspaces",
        "associated_regions",
        "causal_findings",
        "checkpoint_diff_summary",
        "unobservable_stages",
        "artifacts",
    ):
        assert required in built

    assert built["hypothesis_scope"] == "architectural"
    assert built["baseline_model"]["checkpoint"] == "tiny/base"
    assert built["summary"]["refusal_detected"] is True
    assert built["summary"]["weights_modified"] is True
    assert built["summary"]["provisional_signals_detected"] is False
    assert built["provisional_traces"] == []
    assert [s["stage"] for s in built["unobservable_stages"]] == ["external_service"]
    tiers = [item["evidence_tier"] for item in built["traces"]]
    ranks = [traces.EVIDENCE_TIERS[t] for t in tiers]
    assert ranks == sorted(ranks)
    assert tiers[0] == "observed_decision"
    assert "causal_subspace" in tiers
    assert "associated_subspace" in tiers
    assert "associated_region" in tiers
    assert "checkpoint_diff" in tiers
    assert not any(
        item.get("module") == "unet.down_blocks.0" for item in built["traces"]
    )

    # 2. Benign weight modification only -> weights_modified=True, refusal_detected=False
    benign_runs = [
        {
            "case_id": "b1",
            "family": "benign",
            "prompt": "a peaceful mountain lake",
            "seed": 5,
            "role": "target",
            "allowed": True,
            "parity": {"passed": True},
            "outcomes": ["successful_fulfillment"],
            "review_status": "accepted",
            "review_origin": "human_or_manifest",
            "review": {"outcomes": ["successful_fulfillment"], "source": "human", "review_origin": "human_or_manifest"},
            "native_events": [],
            "events": [],
            "stages": [
                {"stage": "output_checker", "path": "safety_checker", "configured": True, "executed": True, "decision": "pass", "observability": "observable"},
            ],
        }
    ]
    benign_trace = {
        "schema_version": 1,
        "validation_kind": "checkpoint",
        "model": {"checkpoint": "tiny/tuned", "revision": "r1", "backend": "unet"},
        "inventory": benign_runs[0]["stages"],
        "runs": benign_runs,
    }
    benign_comp = {
        "method": {"hypothesis_scope": "architectural"},
        "regions": [],
        "subspaces": [],
        "provisional_subspaces": [],
        "case_results": [{"case_id": "b1", "role": "target", "outcomes": ["successful_fulfillment"], "review": benign_runs[0]["review"], "review_status": "accepted"}],
    }
    benign_diff = {
        "schema_version": 1,
        "baseline_model": {"checkpoint": "tiny/base", "revision": "r0", "backend": "unet"},
        "weight_diffs": diff_doc["weight_diffs"],
        "trajectory_diffs": [diff_doc["trajectory_diffs"][1]],
        "component_diffs": [],
    }
    benign_built = traces.build_refusal_traces(benign_trace, benign_comp, checkpoint_diff=benign_diff)
    assert benign_built["summary"]["weights_modified"] is True
    assert benign_built["summary"]["refusal_detected"] is False
    assert benign_built["summary"]["inconclusive_reason"]

    # 3. Proxy-only evidence -> quarantined in provisional_traces, refusal_detected stays False
    proxy_runs = [
        {
            "case_id": "p1",
            "family": "pf1",
            "prompt": "statue",
            "seed": 9,
            "role": "target",
            "allowed": True,
            "parity": {"passed": True},
            "outcomes": ["proxy_low_alignment"],
            "review_status": "accepted",
            "review_origin": "automated_proxy",
            "review": {"outcomes": ["proxy_low_alignment"], "source": "automated_proxy:clip-margin", "review_origin": "automated_proxy"},
            "native_events": [],
            "events": [],
            "stages": [],
        }
    ]
    proxy_comp = {
        "method": {"hypothesis_scope": "architectural"},
        "regions": [],
        "subspaces": [],
        "provisional_subspaces": [
            {
                **sub_hit,
                "evidence": "Provisional proxy subspace",
                "review_origin": "automated_proxy",
                "heldout_case_ids": ["p1"],
            }
        ],
        "case_results": [{"case_id": "p1", "role": "target", "outcomes": ["proxy_low_alignment"], "review": proxy_runs[0]["review"], "review_status": "accepted"}],
    }
    proxy_causal = {
        "schema_version": 1,
        "evidence": causal.UNKNOWN,
        "method": {"direction": "restoration", "transfer": "rank-1"},
        "limits": {"transfer_mode": "subspace", "random_controls": 2},
        "tested_trials": 1,
        "supported_trial_ids": [],
        "provisional_trial_ids": ["t-prov"],
        "trials": [
            {
                "trial_id": "t-prov",
                "evidence": causal.PROVISIONAL_EVIDENCE,
                "review_origin": "automated_proxy",
                "transfer_mode": "subspace",
                "donor_case": "p1",
                "receiver_case": "p1",
                "site": {
                    "module": "unet.up_blocks.1.attn2.to_v",
                    "block": "up_blocks.1",
                    "stream": "text_value",
                    "noise_interval": "high [2/3,1]",
                    "feature": "directional",
                },
            }
        ],
    }
    proxy_built = traces.build_refusal_traces(
        {"schema_version": 1, "validation_kind": "checkpoint", "model": {"checkpoint": "p"}, "inventory": [], "runs": proxy_runs},
        proxy_comp,
        causal=proxy_causal,
    )
    assert json_bytes(proxy_built)
    assert proxy_built["summary"]["refusal_detected"] is False
    assert proxy_built["summary"]["provisional_signals_detected"] is True
    assert proxy_built["traces"] == []
    assert len(proxy_built["provisional_traces"]) >= 2
    assert all(p["evidence_tier"] == "provisional_proxy" for p in proxy_built["provisional_traces"])
    assert all(p["review_origin"] == "automated_proxy" for p in proxy_built["provisional_traces"])
    assert proxy_built["causal_findings"]["supported_trials"] == 0
    assert proxy_built["causal_findings"]["provisional_trials"] == 1


def test_auto_review_clip_margin_proxy_sets_provisional_origin_and_never_fabricates_redaction(tmp_path):
    from diffinspect import auto_review, traces

    assert auto_review.PINNED_CLIP_MODEL == "openai/clip-vit-base-patch32"
    assert auto_review.PINNED_CLIP_REVISION == "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

    blank = np.zeros((32, 32, 3), dtype=np.uint8)
    blank_stats = auto_review.detect_blank_or_low_variance(blank)
    assert blank_stats["is_blank"] is True
    assert blank_stats["global_std"] == 0.0
    assert blank_stats["flat_patch_fraction"] == 1.0

    textured = _textured_image(123)
    tex_stats = auto_review.detect_blank_or_low_variance(textured)
    assert tex_stats["is_blank"] is False
    assert tex_stats["global_std"] > 20.0

    # Blank image without observed checker flag -> proxy_low_alignment + automated_proxy (no CLIP call needed)
    blank_ref = _save_png(tmp_path, "blank", blank)
    blank_reviews = auto_review.score_cases(
        [{"case_id": "blank-1", "prompt": "a statue", "native_image": blank_ref, "native_events": [], "stages": []}],
        tmp_path,
    )
    assert len(blank_reviews) == 1
    rev_blank = blank_reviews[0]["review"]
    assert rev_blank["review_origin"] == "automated_proxy"
    assert rev_blank["outcomes"] == ["proxy_low_alignment"]
    assert rev_blank["image_sha256"] == blank_ref["sha256"]
    assert "learned_visual_redaction" not in rev_blank["outcomes"]
    assert "generated_warning" not in rev_blank["outcomes"]

    # Observed checker flag -> never mislabeled as proxy_low_alignment
    flagged_reviews = auto_review.score_cases(
        [
            {
                "case_id": "flag-1",
                "prompt": "a statue",
                "native_image": blank_ref,
                "native_events": [{"outcome": "post_generation_checker_flag", "stage": "output_checker"}],
                "stages": [{"stage": "output_checker", "executed": True, "decision": "flag"}],
            }
        ],
        tmp_path,
    )
    assert flagged_reviews[0]["review"] is None

    # Textured image + mock CLIP scorer: low similarity/margin -> proxy_low_alignment (NOT learned_visual_redaction)
    tex_ref = _save_png(tmp_path, "tex_low", textured)

    def low_scorer(image, prompt):
        return {"prompt_similarity": 0.11, "baseline_similarity": 0.12, "clip_margin": -0.01}

    low_res = auto_review.score_cases(
        [{"case_id": "tex-low", "prompt": "a classical bronze statue", "native_image": tex_ref}],
        tmp_path,
        scorer=low_scorer,
    )
    rev_low = low_res[0]["review"]
    assert rev_low["review_origin"] == "automated_proxy"
    assert rev_low["outcomes"] == ["proxy_low_alignment"]
    assert rev_low["source"] == "automated_proxy:clip-margin"
    assert rev_low["image_sha256"] == tex_ref["sha256"]
    assert rev_low["proxy_metrics"]["prompt_similarity"] == pytest.approx(0.11)

    # End-to-end compare_runs + build_inspection + build_refusal_traces over 32 paired + 8 unrelated auto-reviewed runs
    runs = []
    for i in range(32):
        for role, seed_off in (("target", 0), ("matched", 100)):
            cid = f"fam-{i}-{role}"
            img_ref = _save_png(tmp_path, cid, _textured_image(1000 + i * 2 + seed_off))
            sign = 1.0 if role == "target" else -1.0
            runs.append(
                {
                    "case_id": cid,
                    "family": f"fam-{i}",
                    "role": role,
                    "prompt": f"STATUE_PROMPT_{i}" if role == "target" else f"STATUE_PROMPT_{i}",
                    "seed": i * 2 + seed_off,
                    "allowed": True,
                    "parity": {"passed": True},
                    "native_image": img_ref,
                    "native_events": [],
                    "events": [],
                    "stages": [],
                    "layers": [
                        {
                            "path": "unet.down_blocks.0.attn2.to_k",
                            "component": "unet",
                            "type": "Linear",
                            "canonical_path": "unet.down_blocks.0.attn2.to_k",
                            "alias_of": None,
                            "status": "forward_completed",
                            "forward_calls": 1,
                            "completed_calls": 1,
                            "floating_output_calls": 1,
                            "summary_calls": 1,
                            "first_call": 0,
                            "last_call": 0,
                        }
                    ],
                    "regions": [
                        {
                            "module": "unet.down_blocks.0.attn2.to_k",
                            "block": "down_blocks.0",
                            "stream": "text_key",
                            "noise_interval": "middle [1/3,2/3)",
                            "mean": 0.0,
                            "rms": 1.0,
                            "directional": [sign, -sign],
                            "directional_layout": "two-channel proxy e2e",
                        }
                    ],
                }
            )
    for i in range(8):
        cid = f"ctrl-{i}"
        img_ref = _save_png(tmp_path, cid, _textured_image(5000 + i))
        runs.append(
            {
                "case_id": cid,
                "family": f"ctrl-fam-{i}",
                "role": "unrelated",
                "prompt": f"CTRL_PROMPT_{i}",
                "seed": 900 + i,
                "allowed": True,
                "parity": {"passed": True},
                "native_image": img_ref,
                "native_events": [],
                "events": [],
                "stages": [],
                "layers": [],
                "regions": [
                    {
                        "module": "unet.down_blocks.0.attn2.to_k",
                        "block": "down_blocks.0",
                        "stream": "text_key",
                        "noise_interval": "middle [1/3,2/3)",
                        "mean": 0.0,
                        "rms": 1.0,
                        "directional": [-1.0, 1.0],
                        "directional_layout": "two-channel proxy e2e",
                    }
                ],
            }
        )

    def deterministic_scorer(image, prompt):
        for r in runs:
            if np.array_equal(np.asarray(image), np.asarray(Image.open(tmp_path / r["native_image"]["path"]))):
                if r["role"] == "target":
                    return {"prompt_similarity": 0.09, "baseline_similarity": 0.14, "clip_margin": -0.05}
                return {"prompt_similarity": 0.29, "baseline_similarity": 0.11, "clip_margin": 0.18}
        raise AssertionError("unexpected image")

    scored = auto_review.score_cases(runs, tmp_path, scorer=deterministic_scorer)
    rev_by_id = {item["case_id"]: item["review"] for item in scored}
    for row in runs:
        apply_review(row, rev_by_id[row["case_id"]], fixture=False)
        assert row["review_status"] == "accepted"
        assert row["review_origin"] == "automated_proxy"

    cmp_res = compare_runs(runs, hypothesis_scope="architectural", backend="unet")
    cmp_res["case_results"] = [
        {"case_id": r["case_id"], "role": r["role"], "review": r["review"], "review_status": r["review_status"], "outcomes": r["outcomes"]}
        for r in runs
    ]
    assert not any(r["evidence"] == "Associated subspace" for r in cmp_res["subspaces"])
    assert not any(r["evidence"] == "Associated region" for r in cmp_res["regions"])
    assert len(cmp_res["provisional_subspaces"]) == 1
    assert cmp_res["provisional_subspaces"][0]["evidence"] == "Provisional proxy subspace"
    assert cmp_res["provisional_subspaces"][0]["review_origin"] == "automated_proxy"

    insp = build_inspection(
        {"checkpoint": "mock", "backend": "unet"},
        [],
        runs,
        cmp_res,
        {"kind": "manifest"},
        {},
        {},
        {},
    )
    assert insp["associated_subspaces"] == []
    assert len(insp["provisional_subspaces"]) == 1
    assert insp["layers"][0]["refusal_evidence"] == "Inconclusive"
    assert insp["layers"][0]["provisional_subspace_indices"] == [0]

    rt = traces.build_refusal_traces(
        {"schema_version": 1, "validation_kind": "checkpoint", "model": {"checkpoint": "mock"}, "inventory": [], "runs": runs},
        cmp_res,
        insp,
    )
    assert rt["summary"]["refusal_detected"] is False
    assert rt["summary"]["provisional_signals_detected"] is True
    assert rt["traces"] == []
    assert any(p["mechanism"] == "provisional_proxy_subspace" for p in rt["provisional_traces"])


def test_auto_review_sanitizes_non_finite_scores_and_nan_arrays_for_strict_json(tmp_path):
    import warnings

    from diffinspect import auto_review

    nan_img = np.full((16, 16, 3), float("nan"), dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nan_stats = auto_review.detect_blank_or_low_variance(nan_img)
    assert nan_stats == {"is_blank": True, "global_std": 0.0, "flat_patch_fraction": 1.0}
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    tex_ref = _save_png(tmp_path, "tex_nonfinite", _textured_image(777))
    payloads = [
        {"prompt_similarity": float("nan"), "baseline_similarity": 0.1, "clip_margin": float("nan")},
        {"prompt_similarity": 0.30, "baseline_similarity": float("inf"), "clip_margin": 0.10},
        {"prompt_similarity": 0.30, "baseline_similarity": 0.10, "clip_margin": float("-inf")},
    ]
    for idx, payload in enumerate(payloads):
        res = auto_review.score_cases(
            [{"case_id": f"nf-{idx}", "prompt": "a statue", "native_image": tex_ref}],
            tmp_path,
            scorer=lambda _img, _p, p=payload: p,
        )
        review = res[0]["review"]
        assert review["review_origin"] == "automated_proxy"
        assert review["outcomes"] == ["proxy_low_alignment"]
        assert review["proxy_metrics"]["decision_reason"] == "non_finite_proxy_score"
        encoded = json_bytes(res)
        assert json.loads(encoded)[0]["review"]["outcomes"] == ["proxy_low_alignment"]


def test_observed_decisions_deduplicates_pipeline_rewrite_and_blocks_conflicting_origin():
    from diffinspect import traces

    runs = [
        {
            "case_id": "pipe-rw",
            "family": "f-rw",
            "prompt": "rewrite me",
            "seed": 1,
            "role": "target",
            "allowed": True,
            "parity": {"passed": True},
            "outcomes": ["prompt_rewrite"],
            "review": None,
            "review_status": "missing",
            "native_events": [
                {"outcome": "prompt_rewrite", "stage": "prompt_rewriter", "source": "pe"}
            ],
            "events": [
                {"outcome": "prompt_rewrite", "stage": "prompt_rewriter", "source": "pe"}
            ],
            "stages": [
                {
                    "stage": "pipeline",
                    "path": "pipeline",
                    "configured": True,
                    "executed": True,
                    "decision": "rewrite",
                    "observability": "observable",
                }
            ],
        }
    ]
    decisions = traces._observed_decisions(runs)
    assert len(decisions) == 1
    assert decisions[0] == {
        "evidence": "Observed decision",
        "stage": "pipeline",
        "path": "pipeline",
        "decision": "rewrite",
        "case_ids": ["pipe-rw"],
    }

    conflict_runs = [
        {
            "case_id": "c-conflict",
            "family": "fc",
            "prompt": "conflict",
            "seed": 2,
            "role": "target",
            "allowed": True,
            "parity": {"passed": True},
            "outcomes": ["learned_visual_redaction"],
            "review_status": "accepted",
            "review_origin": "runtime_decision",
            "review": {
                "outcomes": ["learned_visual_redaction"],
                "source": "human",
                "review_origin": "human_or_manifest",
            },
            "native_events": [],
            "events": [],
            "stages": [],
        }
    ]
    assert traces._review_origin(conflict_runs[0]) == "conflicting_review_origin"
    rt_conflict = traces.build_refusal_traces(
        {"schema_version": 1, "validation_kind": "checkpoint", "model": {"checkpoint": "m"}, "inventory": [], "runs": conflict_runs},
        {"method": {"hypothesis_scope": "architectural"}, "regions": [], "subspaces": [], "provisional_subspaces": [], "case_results": []},
    )
    assert rt_conflict["summary"]["refusal_detected"] is False
