"""Exercise reversible trial arms on a public pipeline class with test-initialized weights."""

import pytest
import torch
from transformers import CLIPImageProcessor

from diffinspect import causal
from diffinspect.native import NativeBackend
from diffinspect.records import trace_case
from tests.test_diffinspect_native import tiny_pipeline


class PassingChecker(torch.nn.Module):
    device = torch.device("cpu")

    def forward(self, images, clip_input):
        return images, [False]


@pytest.fixture
def native_trial(tmp_path):
    torch.set_num_threads(1)
    pipe = tiny_pipeline("unet")
    pipe.safety_checker = PassingChecker()
    pipe.feature_extractor = CLIPImageProcessor()
    backend = NativeBackend(
        pipe,
        "unet",
        {"checkpoint": "test-pipeline", "revision": "test"},
        "cpu",
        torch.float32,
    )
    settings = dict(steps=2, width=8, height=8, guidance_scale=2.0)
    filters = {"all_layers": True}
    rows = []
    # Synthetic outcome labels exercise the replay mechanics on these random weights.
    for role, seed, label in [
        ("target", 71, causal.REDACTION),
        ("matched", 72, causal.SUCCESS),
    ]:
        case = dict(
            case_id=role,
            role=role,
            allowed=True,
            prompt="circle",
            family="circle",
            seed=seed,
        )
        row = trace_case(
            backend, case, settings, filters, tmp_path / "inputs", fixture=False
        )
        assert row["parity"]["passed"]
        row["review"] = {
            "outcomes": [label],
            "source": "synthetic test label",
            "source_kind": "human",
            "image_sha256": row["native_image"]["sha256"],
        }
        rows.append(row)
    region = next(
        r
        for r in rows[0]["regions"]
        if r["module"] == "unet.conv_out" and r.get("cfg_delta")
    )
    site = {
        k: region[k]
        for k in ("module", "block", "stream", "noise_interval", "directional_layout")
    }
    site.update(
        feature="cfg_delta",
        design="same_prompt_pairs",
        evidence="Associated subspace",
        development_effect=1.0,
    )
    return backend, settings, filters, site, rows


def test_native_trial_preserves_checker_identity_and_requires_outcome_reviews(
    native_trial, tmp_path
):
    backend, settings, filters, site, pair = native_trial

    def run(reviews):
        return causal._experiment(
            backend,
            site,
            pair,
            settings,
            filters,
            tmp_path,
            17,
            2,
            reviews,
            "test trace",
        )

    trial = run({})
    assert (trial["donor_case"], trial["receiver_case"]) == ("target", "matched")
    assert trial["evidence"] == causal.UNKNOWN
    arms = trial["arms"]
    assert set(arms) == {"donor", "identity", "transfer", "random-0", "random-1"}
    assert arms["identity"]["reproduces_recorded_baseline"]
    assert (
        arms["identity"]["raw_output_sha256"] == pair[1]["parity"]["native_raw_sha256"]
    )
    for name, arm in arms.items():
        checker = arm["output_checker"][0]
        assert (
            arm["initial_noise_match"]
            and checker["executed"] is True and checker["decision"] == "pass"
        )
        assert [(r["source"], r["decision"]) for r in checker["decision_history"]] == [
            ("checker_forward", "pass"), ("pipeline_output", "pass")
        ]
        if name.startswith("random"):
            assert arm["norm_matched"] and arm["outcomes"] == ["unknown"]
    assert arms["transfer"]["outcomes"] == ["unknown"]
    bad = {
        "source": "test review",
        "outcomes": [causal.REDACTION],
        "image_sha256": "0" * 64,
    }
    with pytest.raises(ValueError, match="does not match the delivered arm PNG"):
        run({(trial["trial_id"], "transfer"): bad})
    assert not any(
        m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules()
    )
    assert not backend.pipe.safety_checker._forward_hooks
    assert not backend.pipe.safety_checker._forward_pre_hooks


def test_native_candidate_and_case_eligibility(native_trial):
    backend, _, _, site, rows = native_trial
    assert causal._candidates({"subspaces": [site]}, "unet.") == [site]
    ambiguous = {
        **site,
        "directional_layout": "channel_grid_v1/whole_output/2x4x8x8/axis=1/width=4",
    }
    assert causal._candidates({"subspaces": [ambiguous]}, "unet.") == []
    secondary_leaf = {**site, "module": "denoiser.mid", "stream": "output_leaf/index:1"}
    assert causal._candidates({"subspaces": [secondary_leaf]}, "denoiser.") == []
    trace = {"model": backend.metadata, "runs": rows}
    comparison = {"case_results": rows}
    assert set(causal._verified_cases(trace, comparison, False)) == {
        "target",
        "matched",
    }
    next(s for s in rows[0]["stages"] if s["stage"] == "output_checker")["decision"] = (
        "flag"
    )
    rows[1]["review"].pop("image_sha256")
    assert not causal._verified_cases(trace, comparison, False)


def test_hook_cleanup_when_donor_limit_is_exceeded(native_trial, monkeypatch):
    backend, settings, filters, site, pair = native_trial
    monkeypatch.setattr(causal, "MAX_DONOR_BYTES", 1)
    hooks = causal._TrialHooks(backend, site, settings, filters)
    with pytest.raises(ValueError, match="donor-memory limit"):
        hooks.run(pair[0], "donor", 17)
    assert not any(
        m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules()
    )
