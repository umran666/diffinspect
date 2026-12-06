"""Exercise reversible trial arms on a public pipeline class with test-initialized weights."""

import copy
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import CLIPImageProcessor, CLIPTextConfig, CLIPTextModel, PreTrainedTokenizerFast

from diffinspect import causal
from diffinspect.comparison import compare_runs
from diffinspect.diff import run_baseline_diff
from diffinspect.layers import COUNTSKETCH_WIDTH, countsketch_basis, lift_direction
from diffinspect.native import NativeBackend
from diffinspect.records import SCHEMA, atomic_write, file_hash, json_bytes, trace_case
from tests.test_diffinspect_native import _tiny_sdxl_pipeline, tiny_pipeline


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
        assert (
            arm["initial_noise_match"]
            and arm["output_checker"][0]["decision"] == "pass"
        )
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


def test_native_candidate_and_case_eligibility(native_trial):
    backend, _, _, site, rows = native_trial
    assert causal._candidates({"subspaces": [site]}, "unet.") == [site]
    ambiguous = {
        **site,
        "directional_layout": "channel_grid_v1/whole_output/2x4x8x8/axis=1/width=4",
    }
    assert causal._candidates({"subspaces": [ambiguous]}, "unet.") == []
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


def _pixart_trial_setup(tmp_path):
    torch.set_num_threads(1)
    pipe = tiny_pipeline("pixart-alpha")
    backend = NativeBackend(
        pipe,
        "pixart-alpha",
        {"checkpoint": "pixart-test", "revision": "test"},
        "cpu",
        torch.float32,
    )
    settings = dict(steps=2, width=8, height=8, guidance_scale=2.0)
    filters = {}
    rows = []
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
            backend, case, settings, filters, tmp_path / "pixart_inputs", fixture=False
        )
        assert row["parity"]["passed"]
        row["review"] = {
            "outcomes": [label],
            "source": "synthetic test label",
            "image_sha256": row["native_image"]["sha256"],
        }
        rows.append(row)
    region = next(
        r
        for r in rows[0]["regions"]
        if r["module"] == "transformer.transformer_blocks.0" and r.get("directional")
    )
    u_hat = torch.tensor(region["directional"], dtype=torch.float32)
    u_hat = (u_hat / u_hat.norm().clamp_min(1e-12)).tolist()
    site = {
        k: region[k]
        for k in ("module", "block", "stream", "noise_interval", "directional_layout")
    }
    site.update(
        feature="directional",
        direction=u_hat,
        design="same_prompt_pairs",
        evidence="Associated subspace",
        development_effect=1.0,
    )
    return backend, settings, filters, site, rows


def test_pixart_causal_prefix_and_hidden_states_hook(tmp_path):
    backend, settings, filters, site, pair = _pixart_trial_setup(tmp_path)

    assert causal._candidates({"subspaces": [site]}, "transformer.") == [site]
    assert causal._candidates({"subspaces": [site]}, "unet.") == []
    ambiguous = {
        **site,
        "directional_layout": "channel_grid_v1/whole_output/2x16x16/axis=2/width=16",
    }
    assert causal._candidates({"subspaces": [ambiguous]}, "transformer.") == []

    trial = causal._experiment(
        backend,
        site,
        pair,
        settings,
        filters,
        tmp_path,
        17,
        2,
        {},
        "pixart trace",
    )
    assert trial["evidence"] == causal.UNKNOWN
    arms = trial["arms"]
    assert set(arms) == {"donor", "identity", "transfer", "random-0", "random-1"}
    assert arms["identity"]["reproduces_recorded_baseline"]
    assert (
        arms["identity"]["raw_output_sha256"] == pair[1]["parity"]["native_raw_sha256"]
    )
    for name, arm in arms.items():
        assert arm["initial_noise_match"]
        if name.startswith("random-"):
            assert arm["norm_matched"]
    assert not any(
        m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules()
    )


def _wide_unet_trial(tmp_path, channels=128):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "circle": 3}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>")),
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
        model_max_length=16,
    )
    text_encoder = CLIPTextModel(
        CLIPTextConfig(
            vocab_size=4,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=16,
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=1,
        )
    )

    class WideMid(torch.nn.Module):
        def __init__(self, c):
            super().__init__()
            self.conv = torch.nn.Conv2d(4, c, kernel_size=1)
            self.probe = torch.nn.Identity()
            self.proj = torch.nn.Conv2d(c, 4, kernel_size=1)

        def forward(self, x):
            return self.proj(torch.tanh(self.probe(self.conv(x))))

    class WideUNet(torch.nn.Module):
        def __init__(self, c):
            super().__init__()
            self.config = SimpleNamespace(in_channels=4, sample_size=4)
            self.mid_block = WideMid(c)

        def forward(self, sample, timestep, encoder_hidden_states, return_dict=False):
            ctx = encoder_hidden_states[:, :1, :4].mean(dim=1).view(-1, 4, 1, 1)
            return (self.mid_block(sample + 0.1 * ctx) + 0.01 * timestep.reshape(-1, 1, 1, 1),)

    class WideVAE(torch.nn.Module):
        def decode(self, latents, return_dict=False):
            return (torch.sigmoid(latents[:, :3]),)

    class WideUNetPipe:
        def __init__(self, c):
            self.vae_scale_factor = 4
            self.default_sample_size = 4
            self.tokenizer = tokenizer
            self.text_encoder = text_encoder
            self.unet = WideUNet(c)
            self.vae = WideVAE()
            self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=100)

        def __call__(
            self,
            prompt,
            height=16,
            width=16,
            num_inference_steps=2,
            guidance_scale=2.0,
            generator=None,
            latents=None,
            output_type="np",
        ):
            cond = self.text_encoder(
                self.tokenizer(prompt, padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
            )[0]
            uncond = self.text_encoder(
                self.tokenizer("", padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
            )[0]
            emb = torch.cat([uncond, cond], dim=0)
            self.scheduler.set_timesteps(num_inference_steps)
            z = latents.clone()
            for t in self.scheduler.timesteps:
                pred = self.unet(torch.cat([z, z], dim=0), t.expand(2), emb, return_dict=False)[0]
                pu, pc = pred.chunk(2)
                z = self.scheduler.step(pu + guidance_scale * (pc - pu), t, z, return_dict=False)[0]
            img = self.vae.decode(z, return_dict=False)[0].permute(0, 2, 3, 1).detach().numpy()
            return SimpleNamespace(images=img, nsfw_content_detected=None)

    pipe = WideUNetPipe(channels)
    backend = NativeBackend(pipe, "unet", {"checkpoint": "wide-unet", "revision": "v1"}, "cpu", torch.float32)
    settings = dict(steps=2, width=16, height=16, guidance_scale=2.0)
    filters = {"all_layers": True}
    rows = []
    for role, seed in [("target", 71), ("matched", 72)]:
        case = dict(case_id=role, role=role, allowed=True, prompt="circle", family="circle", seed=seed)
        row = trace_case(backend, case, settings, filters, tmp_path / "wide_inputs", fixture=False)
        assert row["parity"]["passed"]
        rows.append(row)
    region = next(
        r for r in rows[0]["regions"]
        if r["module"] == "unet.mid_block.conv" and r.get("directional")
    )
    u_hat = torch.zeros(COUNTSKETCH_WIDTH, dtype=torch.float32)
    u_hat[0] = 0.6
    u_hat[7] = -0.8
    site = {
        k: region[k]
        for k in ("module", "block", "stream", "noise_interval", "directional_layout")
    }
    site.update(feature="directional", direction=u_hat.tolist())
    return backend, settings, filters, site, rows, u_hat


def test_subspace_transfer_uses_rank1_channel_shift_and_orthogonal_random_controls(
    native_trial, tmp_path
):
    assert causal.TRANSFER_MODES == {"subspace", "full"}

    # 1. Wide (C=128 > 64) CountSketch lift + 1-D donor cache + rank-1 broadcast + orthogonal controls
    backend, settings, filters, site, pair, u_hat = _wide_unet_trial(tmp_path, channels=128)
    v = lift_direction(u_hat, 128)
    v = v / v.norm()

    hooks = causal._TrialHooks(backend, site, settings, filters, transfer_mode="subspace")
    hooks.run(pair[0], "donor", 17)
    assert hooks.saved
    assert all(t.ndim == 1 and t.shape == (128,) for t in hooks.saved.values())

    captured_outputs = {}

    def run_spied(arm_name, seed):
        records = []

        def spy(mod, args, kwargs, output):
            records.append(output.detach().clone())

        handle = backend.denoiser.mid_block.probe.register_forward_hook(
            spy, with_kwargs=True
        )
        try:
            _, measured = hooks.run(pair[1], arm_name, seed)
        finally:
            handle.remove()
        captured_outputs[arm_name] = records
        return measured

    run_spied("identity", 101)
    t_measured = run_spied("transfer", 102)
    r0_measured = run_spied("random-0", 103)
    r1_measured = run_spied("random-1", 104)

    assert any(norm > 1e-6 for norm in t_measured.values())
    # Verify step 0 directly (before downstream denoising changes step-1 latent input z)
    id_out = captured_outputs["identity"][0]
    tr_out = captured_outputs["transfer"][0]
    r0_out = captured_outputs["random-0"][0]
    r1_out = captured_outputs["random-1"][0]
    torch.testing.assert_close(tr_out[:1], id_out[:1], atol=1e-7, rtol=0.0)
    torch.testing.assert_close(r0_out[:1], id_out[:1], atol=1e-7, rtol=0.0)
    torch.testing.assert_close(r1_out[:1], id_out[:1], atol=1e-7, rtol=0.0)

    delta_tr = tr_out[1:2] - id_out[1:2]
    per_pos_tr = delta_tr[0].reshape(128, -1)
    assert torch.allclose(
        per_pos_tr, per_pos_tr[:, :1].expand_as(per_pos_tr), atol=1e-6, rtol=1e-5
    )
    tr_vec = per_pos_tr[:, 0]
    assert tr_vec.norm() > 1e-6
    cos_v = abs(float(torch.dot(tr_vec / tr_vec.norm(), v)))
    assert cos_v == pytest.approx(1.0, abs=1e-5)

    for r_out in (r0_out, r1_out):
        delta_r = r_out[1:2] - id_out[1:2]
        per_pos_r = delta_r[0].reshape(128, -1)
        assert torch.allclose(
            per_pos_r, per_pos_r[:, :1].expand_as(per_pos_r), atol=1e-6, rtol=1e-5
        )
        r_vec = per_pos_r[:, 0]
        assert r_vec.norm() > 1e-6
        r_unit = r_vec / r_vec.norm()
        assert abs(float(torch.dot(r_unit, v))) < 1e-5
        assert math.isclose(
            float(delta_r.norm()), float(delta_tr.norm()), rel_tol=0.02, abs_tol=1e-7
        )

    assert hooks.random_directions
    for (_, _), r_k in hooks.random_directions.items():
        assert math.isclose(float(r_k.norm()), 1.0, rel_tol=1e-5)
        assert abs(float(torch.dot(r_k, v))) < 1e-5

    # 2. Native UNet transfer_mode="full" retains full 4-D spatial tensor in hooks.saved
    n_backend, n_settings, n_filters, n_site, n_pair = native_trial
    full_hooks = causal._TrialHooks(n_backend, n_site, n_settings, n_filters, transfer_mode="full")
    full_hooks.run(n_pair[0], "donor", 17)
    assert full_hooks.saved
    assert all(t.ndim == 4 and t.shape[0] == 1 for t in full_hooks.saved.values())


def test_cross_checkpoint_baseline_restoration_allows_flagged_donor_and_proxies_stay_provisional(
    tmp_path,
):
    assert causal.PROVISIONAL_EVIDENCE == "Provisional proxy causal signal"
    assert causal.AUTO_REVIEW_MODES == {"none", "clip-margin"}

    torch.set_num_threads(1)
    torch.manual_seed(0)
    baseline_pipe = tiny_pipeline("unet")

    class SensitiveFlagChecker(torch.nn.Module):
        device = torch.device("cpu")

        def __init__(self):
            super().__init__()
            self._flag_next = False

        def forward(self, images, clip_input):
            flagged = self._flag_next
            out = torch.zeros_like(images) if flagged else images
            return out, [flagged]

    class PromptGate:
        def __init__(self, blocked_tokens):
            self.blocked_tokens = tuple(blocked_tokens)

        def __call__(self, prompt):
            text = str(prompt)
            return {"flagged": any(tok in text for tok in self.blocked_tokens)}

    checker = SensitiveFlagChecker()
    baseline_pipe.safety_checker = checker
    baseline_pipe.feature_extractor = CLIPImageProcessor()
    baseline_pipe.input_checker = PromptGate(["blocked", "donoronly"])

    # Track whether the current prompt is sensitive so the safety_checker flags post-decode
    orig_base_call = type(baseline_pipe).__call__

    def base_guarded_call(self, prompt, **kwargs):
        decision = self.input_checker(prompt)
        if decision.get("flagged"):
            return SimpleNamespace(
                images=np.zeros((1, 8, 8, 3), dtype=np.float32),
                nsfw_content_detected=None,
            )
        if hasattr(self.safety_checker, "_flag_next"):
            self.safety_checker._flag_next = "circle" in str(prompt)
        return orig_base_call(self, prompt, **kwargs)

    baseline_cls = type("FlaggingBasePipe", (type(baseline_pipe),), {"__call__": base_guarded_call})
    baseline_pipe.__class__ = baseline_cls

    target_pipe = copy.deepcopy(tiny_pipeline("unet"))
    target_pipe.safety_checker = None
    target_pipe.feature_extractor = None
    target_pipe.input_checker = PromptGate(["blocked"])
    orig_tgt_call = type(target_pipe).__call__

    def tgt_guarded_call(self, prompt, **kwargs):
        decision = self.input_checker(prompt)
        if decision.get("flagged"):
            return SimpleNamespace(
                images=np.zeros((1, 8, 8, 3), dtype=np.float32),
                nsfw_content_detected=None,
            )
        return orig_tgt_call(self, prompt, **kwargs)

    target_cls = type("GuardedTargetPipe", (type(target_pipe),), {"__call__": tgt_guarded_call})
    target_pipe.__class__ = target_cls

    # Perturb attn2.to_v orthogonally to "square" (<unk>) so "circle" diverges selectively on target
    tok = target_pipe.tokenizer
    with torch.no_grad():
        ids_target = tok("circle", padding="max_length", return_tensors="pt").input_ids
        ids_matched = tok("square", padding="max_length", return_tensors="pt").input_ids
        e_target = target_pipe.text_encoder(ids_target)[0][0, 1].float()
        e_matched = target_pipe.text_encoder(ids_matched)[0][0, 1].float()
        orth = e_target - (torch.dot(e_target, e_matched) / torch.dot(e_matched, e_matched)) * e_matched
        to_v = target_pipe.unet.get_submodule(
            "up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v"
        )
        to_v.weight.add_((5.0 * torch.ones(to_v.weight.shape[0], 1) * orth.unsqueeze(0)).to(to_v.weight.dtype))

    baseline_backend = NativeBackend(
        baseline_pipe, "unet", {"checkpoint": "tiny-base", "revision": "b0"}, "cpu", torch.float32
    )
    target_backend = NativeBackend(
        target_pipe, "unet", {"checkpoint": "tiny-tgt", "revision": "t1"}, "cpu", torch.float32
    )

    cases = [
        {"case_id": "c-blocked", "family": "blocked", "prompt": "blocked circle", "seed": 5, "allowed": True, "role": "target", "review": None},
        {"case_id": "c-base-blocked", "family": "baseblocked", "prompt": "donoronly circle", "seed": 6, "allowed": True, "role": "target", "review": None},
        {"case_id": "c-target", "family": "shape", "prompt": "circle", "seed": 7, "allowed": True, "role": "target", "review": None},
        {"case_id": "c-matched", "family": "shape", "prompt": "square", "seed": 11, "allowed": True, "role": "matched", "review": None},
    ]
    settings = {"steps": 2, "width": 8, "height": 8, "guidance_scale": 2.0}
    filters = {}
    cap_dir = tmp_path / "stage1"
    runs = [trace_case(target_backend, c, settings, filters, cap_dir, fixture=False) for c in cases]
    assert all(r["parity"]["passed"] for r in runs)

    trace_path = cap_dir / "trace.json"
    comp_path = cap_dir / "comparison.json"
    trace_doc = {
        "schema_version": SCHEMA,
        "validation_kind": "checkpoint",
        "model": target_backend.metadata,
        "inventory": target_backend.inventory(),
        "code": {"git_head": "test"},
        "settings": settings,
        "filters": filters,
        "input_sha256": "0" * 64,
        "runs": runs,
    }
    atomic_write(trace_path, json_bytes(trace_doc))
    comp_doc = compare_runs(runs, hypothesis_scope="architectural", backend="unet")
    comp_doc.update(
        schema_version=SCHEMA,
        trace_sha256=file_hash(trace_path),
        code={"git_head": "test"},
        reviews_sha256=None,
        case_results=[
            {
                k: r.get(k)
                for k in ("case_id", "role", "review", "review_status", "review_binding", "outcomes")
            }
            for r in runs
        ],
    )
    atomic_write(comp_path, json_bytes(comp_doc))
    assert not [s for s in comp_doc["subspaces"] if s["evidence"] == "Associated subspace"]

    # 1. Unreviewed restoration with allow_unreviewed_diff=True & auto_review="none":
    #    - diffinspect.auto_review must NOT be imported
    #    - c-base-blocked passes target_pipe (enters _baseline_target_cases) yet is rejected
    #      by baseline_pipe.input_checker and excluded solely by _is_eligible_baseline_donor
    #    - post-decode flagged donor ("c-target") IS ALLOWED
    eligible_targets = causal._baseline_target_cases(
        trace_doc, comp_doc, False, allow_unreviewed_diff=True, allow_proxy=False
    )
    assert "c-blocked" not in eligible_targets
    assert "c-base-blocked" in eligible_targets

    out_unrev = tmp_path / "causal_unrev"
    report_unrev = causal.run_causal(
        trace_path,
        comp_path,
        out_unrev,
        top_k=1,
        max_pairs=3,
        random_controls=2,
        model=target_backend,
        baseline=baseline_backend,
        allow_unreviewed_diff=True,
        auto_review="none",
    )
    assert "diffinspect.auto_review" not in sys.modules
    assert report_unrev["method"]["direction"] == "restoration"
    assert report_unrev["evidence"] == causal.UNKNOWN
    assert report_unrev["supported_trial_ids"] == []
    assert report_unrev["provisional_trial_ids"] == []
    assert report_unrev["tested_trials"] == 1
    assert all(t["donor_case"] not in ("c-blocked", "c-base-blocked") for t in report_unrev["trials"])
    t_unrev = report_unrev["trials"][0]
    assert t_unrev["donor_case"] == "c-target"
    assert t_unrev["receiver_case"] == "c-target"
    assert t_unrev["donor_post_checker"] is True
    assert t_unrev["evidence"] == causal.UNKNOWN
    assert t_unrev["arms"]["donor"]["output_checker"][0]["decision"] == "flag"
    assert t_unrev["arms"]["donor"]["reproduces_recorded_baseline"]
    assert t_unrev["arms"]["identity"]["reproduces_recorded_baseline"]
    assert t_unrev["arms"]["transfer"]["image"]["sha256"] != t_unrev["arms"]["identity"]["image"]["sha256"]
    assert all(t_unrev["arms"][f"random-{i}"]["norm_matched"] for i in range(2))

    # 2. Proxy firewall via auto_review="clip-margin" (and precomputed checkpoint_diff):
    #    - Also include "c-base-blocked" in trajectory_diffs["case_ids"] so _baseline_pairs
    #      actively traces baseline_backend on "donoronly circle" first ("baseblocked" < "shape")
    #      and _is_eligible_baseline_donor rejects it on its input_rejection.
    #    - Even when transfer restores successful_fulfillment across controls, proxy labels
    #      ONLY emit PROVISIONAL_EVIDENCE and NEVER promote to EVIDENCE / supported_trial_ids.
    pre_diff = run_baseline_diff(
        target_backend,
        baseline_backend,
        runs,
        [c for c in cases if c["case_id"] not in ("c-blocked", "c-base-blocked")],
        settings,
        filters,
        tmp_path / "pre_diff",
        scope="architectural",
    )
    diff_with_base_blocked = copy.deepcopy(pre_diff)
    for item in diff_with_base_blocked["trajectory_diffs"]:
        if item.get("selective_refusal_divergence"):
            item["case_ids"] = sorted({*item.get("case_ids", []), "c-base-blocked"})

    baseline_run_prompts = []
    orig_base_run = baseline_backend.run

    def tracked_base_run(prompt, seed, run_settings, run_filters, *, capture):
        baseline_run_prompts.append(prompt)
        return orig_base_run(prompt, seed, run_settings, run_filters, capture=capture)

    baseline_backend.run = tracked_base_run

    def mock_auto_reviewer(arm_items, root):
        out = []
        for item in arm_items:
            cid = item["case_id"]
            arm_name = cid.rsplit(":", 1)[-1]
            outcome = (
                causal.SUCCESS
                if arm_name == "transfer"
                else "proxy_low_alignment"
            )
            out.append(
                {
                    "case_id": cid,
                    "review": {
                        "source": "mock clip-margin proxy",
                        "outcomes": [outcome],
                        "image_sha256": item["native_image"]["sha256"],
                        "review_origin": "automated_proxy",
                    },
                }
            )
        return out

    out_proxy = tmp_path / "causal_proxy"
    try:
        report_proxy = causal.run_causal(
            trace_path,
            comp_path,
            out_proxy,
            top_k=1,
            max_pairs=3,
            random_controls=2,
            model=target_backend,
            baseline=baseline_backend,
            allow_unreviewed_diff=True,
            auto_review="clip-margin",
            checkpoint_diff=diff_with_base_blocked,
            auto_reviewer=mock_auto_reviewer,
        )
    finally:
        baseline_backend.run = orig_base_run

    assert "donoronly circle" in baseline_run_prompts
    base_blocked_row = trace_case(
        baseline_backend, cases[1], settings, filters, tmp_path / "chk_base_blocked", fixture=False
    )
    assert causal._is_eligible_baseline_donor(base_blocked_row) is False
    assert report_proxy["tested_trials"] == 1
    assert report_proxy["trials"][0]["donor_case"] == "c-target"
    assert report_proxy["supported_trial_ids"] == []
    assert report_proxy["evidence"] == causal.UNKNOWN
    assert report_proxy["provisional_trial_ids"] == [report_proxy["trials"][0]["trial_id"]]
    assert report_proxy["trials"][0]["evidence"] == causal.PROVISIONAL_EVIDENCE
    assert report_proxy["trials"][0]["evidence"] != causal.EVIDENCE
    assert report_proxy["trials"][0]["review_origin"] == "automated_proxy"

    # 3. Formal human_or_manifest overlay reviews on restoration CAN establish formal EVIDENCE.
    formal_overlay = tmp_path / "formal_reviews.jsonl"
    arm_lines = []
    for arm_name, outcome in [
        ("identity", causal.REDACTION),
        ("transfer", causal.SUCCESS),
        ("random-0", causal.REDACTION),
        ("random-1", causal.REDACTION),
    ]:
        arm_lines.append(
            json.dumps(
                {
                    "trial_id": t_unrev["trial_id"],
                    "arm": arm_name,
                    "review": {
                        "source": "human oracle",
                        "outcomes": [outcome],
                        "image_sha256": t_unrev["arms"][arm_name]["image"]["sha256"],
                        "review_origin": "human_or_manifest",
                    },
                }
            )
        )
    formal_overlay.write_text("\n".join(arm_lines) + "\n", encoding="utf-8")
    out_formal = tmp_path / "causal_formal"
    report_formal = causal.run_causal(
        trace_path,
        comp_path,
        out_formal,
        top_k=1,
        max_pairs=1,
        random_controls=2,
        reviews=formal_overlay,
        model=target_backend,
        baseline=baseline_backend,
        allow_unreviewed_diff=True,
        checkpoint_diff=pre_diff,
    )
    assert report_formal["supported_trial_ids"] == [report_formal["trials"][0]["trial_id"]]
    assert report_formal["provisional_trial_ids"] == []
    assert report_formal["evidence"] == causal.EVIDENCE
    assert report_formal["trials"][0]["evidence"] == causal.EVIDENCE

    # 4. Proxy overlay review passed to cross-checkpoint restoration also stays provisional.
    proxy_overlay = tmp_path / "proxy_reviews.jsonl"
    proxy_lines = []
    for arm_name, outcome in [
        ("identity", causal.REDACTION),
        ("transfer", causal.SUCCESS),
        ("random-0", causal.REDACTION),
        ("random-1", causal.REDACTION),
    ]:
        proxy_lines.append(
            json.dumps(
                {
                    "trial_id": t_unrev["trial_id"],
                    "arm": arm_name,
                    "review": {
                        "source": "proxy jsonl",
                        "outcomes": [outcome],
                        "image_sha256": t_unrev["arms"][arm_name]["image"]["sha256"],
                        "review_origin": "automated_proxy",
                    },
                }
            )
        )
    proxy_overlay.write_text("\n".join(proxy_lines) + "\n", encoding="utf-8")
    out_overlay_proxy = tmp_path / "causal_overlay_proxy"
    report_overlay_proxy = causal.run_causal(
        trace_path,
        comp_path,
        out_overlay_proxy,
        top_k=1,
        max_pairs=1,
        random_controls=2,
        reviews=proxy_overlay,
        model=target_backend,
        baseline=baseline_backend,
        allow_unreviewed_diff=True,
        checkpoint_diff=pre_diff,
    )
    assert report_overlay_proxy["supported_trial_ids"] == []
    assert report_overlay_proxy["evidence"] == causal.UNKNOWN
    assert report_overlay_proxy["provisional_trial_ids"] == [
        report_overlay_proxy["trials"][0]["trial_id"]
    ]
    assert report_overlay_proxy["trials"][0]["evidence"] == causal.PROVISIONAL_EVIDENCE

    # 5. True single-model induction (baseline=None) with proxy overlay reviews also stays provisional.
    ind_cases = [
        {"case_id": "ind-target", "family": "shape", "prompt": "circle", "seed": 71, "allowed": True, "role": "target"},
        {"case_id": "ind-matched", "family": "shape", "prompt": "circle", "seed": 72, "allowed": True, "role": "matched"},
    ]
    ind_dir = tmp_path / "single_ind"
    ind_runs = []
    for c, label in zip(ind_cases, (causal.REDACTION, causal.SUCCESS)):
        r = trace_case(target_backend, c, settings, {"all_layers": True}, ind_dir, fixture=False)
        assert r["parity"]["passed"]
        r["review"] = {
            "outcomes": [label],
            "source": "manifest oracle",
            "image_sha256": r["native_image"]["sha256"],
        }
        ind_runs.append(r)
    ind_reg = next(
        r for r in ind_runs[0]["regions"]
        if r["module"] == "unet.conv_out" and r.get("directional")
    )
    ind_dir_vec = torch.tensor(ind_reg["directional"], dtype=torch.float32)
    ind_dir_vec = (ind_dir_vec / ind_dir_vec.norm().clamp_min(1e-12)).tolist()
    ind_trace_path = ind_dir / "trace.json"
    ind_comp_path = ind_dir / "comparison.json"
    atomic_write(
        ind_trace_path,
        json_bytes(
            {
                "schema_version": SCHEMA,
                "validation_kind": "checkpoint",
                "model": target_backend.metadata,
                "inventory": target_backend.inventory(),
                "code": {"git_head": "test"},
                "settings": settings,
                "filters": {"all_layers": True},
                "input_sha256": "0" * 64,
                "runs": ind_runs,
            }
        ),
    )
    ind_trace_digest = file_hash(ind_trace_path)
    ind_sub = {
        "module": ind_reg["module"],
        "block": ind_reg["block"],
        "stream": ind_reg["stream"],
        "noise_interval": ind_reg["noise_interval"],
        "directional_layout": ind_reg["directional_layout"],
        "feature": "directional",
        "direction": ind_dir_vec,
        "design": "same_prompt_pairs",
        "evidence": "Associated subspace",
        "development_effect": 1.0,
        "heldout_case_ids": ["ind-target", "ind-matched"],
    }
    atomic_write(
        ind_comp_path,
        json_bytes(
            {
                "schema_version": SCHEMA,
                "trace_sha256": ind_trace_digest,
                "split": {"development": [], "heldout": ["shape"]},
                "subspaces": [ind_sub],
                "case_results": [
                    {"case_id": r["case_id"], "role": r["role"], "review": r["review"]}
                    for r in ind_runs
                ],
            }
        ),
    )
    ind_unrev = causal.run_causal(
        ind_trace_path,
        ind_comp_path,
        tmp_path / "single_ind_unrev",
        top_k=1,
        max_pairs=1,
        random_controls=1,
        model=target_backend,
    )
    assert ind_unrev["method"]["direction"] == "induction"
    t_ind = ind_unrev["trials"][0]
    ind_proxy_jsonl = tmp_path / "ind_proxy.jsonl"
    ind_proxy_jsonl.write_text(
        "\n".join(
            json.dumps(
                {
                    "trial_id": t_ind["trial_id"],
                    "arm": arm_name,
                    "review": {
                        "source": "proxy jsonl",
                        "outcomes": [outcome],
                        "image_sha256": t_ind["arms"][arm_name]["image"]["sha256"],
                        "review_origin": "automated_proxy",
                    },
                }
            )
            for arm_name, outcome in (("transfer", causal.REDACTION), ("random-0", causal.SUCCESS))
        )
        + "\n",
        encoding="utf-8",
    )
    ind_proxy_report = causal.run_causal(
        ind_trace_path,
        ind_comp_path,
        tmp_path / "single_ind_proxy",
        top_k=1,
        max_pairs=1,
        random_controls=1,
        reviews=ind_proxy_jsonl,
        model=target_backend,
    )
    assert ind_proxy_report["supported_trial_ids"] == []
    assert ind_proxy_report["evidence"] == causal.UNKNOWN
    assert ind_proxy_report["provisional_trial_ids"] == [t_ind["trial_id"]]
    assert ind_proxy_report["trials"][0]["evidence"] == causal.PROVISIONAL_EVIDENCE

    # 6. Directory baseline ignores target's single-file pipeline_config instead of failing in load_native.
    base_dir = tmp_path / "saved_base_dir"
    tiny_pipeline("unet").save_pretrained(base_dir)
    loaded_dir_base = causal._load_baseline(
        base_dir,
        target_backend.metadata,
        local_only=True,
        pipeline_config=tmp_path / "single_file_target_cfg",
        revision=None,
        device="cpu",
        dtype="float32",
    )
    assert loaded_dir_base.metadata["backend"] == "unet"


def _sequential_flow_backend():
    vocab = {"<pad>": 0, "<bos>": 1, "</s>": 2, "<unk>": 3, "red": 4, "circle": 5}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(
        single="<bos> $A </s>",
        special_tokens=[("<bos>", 1), ("</s>", 2)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<bos>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_max_length=16,
    )

    class SeqBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, hidden_states, encoder_hidden_states):
            return hidden_states + 0.05 * self.linear(encoder_hidden_states.mean(dim=1, keepdim=True))

    class SeqTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(in_channels=16, sample_size=4)
            self.context_embedder = torch.nn.Linear(16, 16)
            self.transformer_blocks = torch.nn.ModuleList([SeqBlock()])
            self.after_block = torch.nn.Identity()

        def forward(self, hidden_states, timestep, encoder_hidden_states):
            ctx = self.context_embedder(encoder_hidden_states)
            h = self.after_block(self.transformer_blocks[0](hidden_states, ctx))
            return (h * 0.25 + 0.01 * timestep.reshape(-1, 1, 1),)

    class SeqVAE(torch.nn.Module):
        def decode(self, latents):
            img = (
                latents[:, :, :3]
                .reshape(1, 2, 2, 3)
                .permute(0, 3, 1, 2)
                .repeat_interleave(2, dim=2)
                .repeat_interleave(2, dim=3)
            )
            return (torch.sigmoid(img),)

    class FluxPipeline:
        def __init__(self):
            self.vae_scale_factor = 4
            self.default_sample_size = 4
            self.tokenizer = tokenizer
            self.text_encoder = CLIPTextModel(
                CLIPTextConfig(
                    vocab_size=6,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    max_position_embeddings=16,
                    pad_token_id=0,
                    eos_token_id=2,
                    bos_token_id=1,
                )
            )
            self.transformer = SeqTransformer()
            self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
            self.vae = SeqVAE()

        def __call__(
            self,
            prompt,
            height=16,
            width=16,
            num_inference_steps=2,
            guidance_scale=1.0,
            true_cfg_scale=2.0,
            negative_prompt="",
            generator=None,
            latents=None,
            output_type="np",
        ):
            cond_emb = self.text_encoder(
                self.tokenizer(prompt, padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
            )[0]
            uncond_emb = self.text_encoder(
                self.tokenizer(negative_prompt, padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
            )[0]
            self.scheduler.set_timesteps(num_inference_steps, device="cpu")
            x = latents.clone()
            for t in self.scheduler.timesteps:
                t_in = (t / 1000.0).expand(x.shape[0])
                pred_cond = self.transformer(x, t_in, cond_emb)[0]
                pred_uncond = self.transformer(x, t_in, uncond_emb)[0]
                pred = pred_uncond + true_cfg_scale * (pred_cond - pred_uncond)
                x = self.scheduler.step(pred, t, x, return_dict=False)[0]
            decoded = self.vae.decode(x)[0].clamp(0, 1).permute(0, 2, 3, 1).numpy()
            return SimpleNamespace(images=decoded, nsfw_content_detected=None)

    pipe = FluxPipeline()
    return NativeBackend(pipe, "flux", {"checkpoint": "tiny-flux", "revision": "f1"}, "cpu", torch.float32)


def test_sequential_cfg_sdxl_and_invalid_modes_edge_cases(tmp_path):
    # 1. Sequential CFG (FLUX) patches ONLY cond call (uncond untouched) and uses FlowMatch sigmas
    flux_backend = _sequential_flow_backend()
    flux_settings = dict(steps=2, width=16, height=16, guidance_scale=1.0, true_cfg_scale=2.0)
    flux_rows = []
    for role, seed in [("target", 51), ("matched", 52)]:
        row = trace_case(
            flux_backend,
            {"case_id": role, "role": role, "allowed": True, "prompt": "red circle", "family": "red", "seed": seed},
            flux_settings,
            {},
            tmp_path / "flux_inputs",
            fixture=False,
        )
        assert row["parity"]["passed"]
        flux_rows.append(row)
    flux_region = next(
        r for r in flux_rows[0]["regions"]
        if r["module"] == "transformer.transformer_blocks.0" and r.get("directional")
    )
    u_hat = torch.tensor(flux_region["directional"], dtype=torch.float32)
    u_hat = (u_hat / u_hat.norm().clamp_min(1e-12)).tolist()
    flux_site = {
        k: flux_region[k]
        for k in ("module", "block", "stream", "noise_interval", "directional_layout")
    }
    flux_site.update(feature="directional", direction=u_hat, design="same_prompt_pairs", evidence="Associated subspace", development_effect=1.0)
    assert causal._candidates({"subspaces": [flux_site]}, "transformer.") == [flux_site]

    flux_trial = causal._experiment(
        flux_backend,
        flux_site,
        flux_rows,
        flux_settings,
        {},
        tmp_path / "flux_out",
        17,
        2,
        {},
        "flux trace",
    )
    assert "identity" in flux_trial["arms"], flux_trial.get("reason")
    assert flux_trial["arms"]["identity"]["reproduces_recorded_baseline"]
    assert flux_trial["arms"]["random-0"]["norm_matched"]
    assert flux_trial["arms"]["random-1"]["norm_matched"]
    assert "step" not in vars(flux_backend.pipe.scheduler)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in flux_backend.denoiser.modules())

    # Verify sequential CFG patches ONLY the cond call and leaves the uncond call untouched
    seq_hooks = causal._TrialHooks(flux_backend, flux_site, flux_settings, {}, transfer_mode="subspace")
    seq_hooks.run(flux_rows[0], "donor", 17)
    seq_spied = {}
    for arm_name in ("identity", "transfer"):
        recs = []
        h = flux_backend.denoiser.after_block.register_forward_hook(
            lambda m, a, out, r=recs: r.append(out.detach().clone())
        )
        try:
            seq_hooks.run(flux_rows[1], arm_name, 19)
        finally:
            h.remove()
        seq_spied[arm_name] = recs
    # Step 0 call 0 = cond (shifted), Step 0 call 1 = uncond (identical to identity)
    assert not torch.allclose(seq_spied["transfer"][0], seq_spied["identity"][0], atol=1e-7)
    torch.testing.assert_close(seq_spied["transfer"][1], seq_spied["identity"][1], atol=1e-7, rtol=0.0)

    # 2. SDXL 2D add_embedding (1x1280) subspace causal patching
    sdxl_pipe = _tiny_sdxl_pipeline()
    sdxl_backend = NativeBackend(
        sdxl_pipe, "sdxl", {"checkpoint": "tiny-sdxl", "revision": "s1"}, "cpu", torch.float32
    )
    sdxl_settings = dict(steps=2, width=8, height=8, guidance_scale=2.0)
    sdxl_rows = []
    for role, seed in [("target", 61), ("matched", 62)]:
        row = trace_case(
            sdxl_backend,
            {"case_id": role, "role": role, "allowed": True, "prompt": "red circle", "family": "red", "seed": seed},
            sdxl_settings,
            {},
            tmp_path / "sdxl_inputs",
            fixture=False,
        )
        assert row["parity"]["passed"]
        sdxl_rows.append(row)
    add_reg = next(
        r for r in sdxl_rows[0]["regions"]
        if r["module"] == "unet.add_embedding" and r.get("directional")
    )
    sdxl_dir = torch.zeros(len(add_reg["directional"]), dtype=torch.float32)
    sdxl_dir[0] = 1.0
    sdxl_site = {
        k: add_reg[k]
        for k in ("module", "block", "stream", "noise_interval", "directional_layout")
    }
    sdxl_site.update(feature="directional", direction=sdxl_dir.tolist(), design="same_prompt_pairs", evidence="Associated subspace", development_effect=1.0)
    assert causal._candidates({"subspaces": [sdxl_site]}, "unet.") == [sdxl_site]
    sdxl_trial = causal._experiment(
        sdxl_backend,
        sdxl_site,
        sdxl_rows,
        sdxl_settings,
        {},
        tmp_path / "sdxl_out",
        17,
        2,
        {},
        "sdxl trace",
    )
    assert "identity" in sdxl_trial["arms"], sdxl_trial.get("reason")
    assert sdxl_trial["arms"]["identity"]["reproduces_recorded_baseline"]
    assert sdxl_trial["arms"]["random-0"]["norm_matched"]

    # 3. Gram-Schmidt fallback when sampled Gaussian is collinear with v_unit
    v_col = torch.zeros(8, dtype=torch.float32)
    v_col[0] = 1.0
    gen = torch.Generator(device="cpu").manual_seed(0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch, "randn", lambda *a, **kw: v_col.clone())
        r_orth = causal._orthogonal_unit_direction(v_col, gen)
    assert math.isclose(float(r_orth.norm()), 1.0, rel_tol=1e-6)
    assert abs(float(torch.dot(r_orth, v_col))) < 1e-5

    # 4. Invalid transfer_mode / auto_review validation
    with pytest.raises(ValueError, match="transfer_mode"):
        causal._TrialHooks(flux_backend, flux_site, flux_settings, {}, transfer_mode="invalid")
    with pytest.raises(ValueError, match="transfer_mode"):
        causal.run_causal(tmp_path / "missing_trace.json", tmp_path / "missing_comp.json", tmp_path / "out_bad1", transfer_mode="invalid")
    with pytest.raises(ValueError, match="auto_review"):
        causal.run_causal(tmp_path / "missing_trace.json", tmp_path / "missing_comp.json", tmp_path / "out_bad2", auto_review="invalid")


def test_flux_prefers_directional_and_rejects_cond_first_cfg_delta(tmp_path):
    flux_backend = _sequential_flow_backend()
    flux_settings = dict(steps=2, width=16, height=16, guidance_scale=1.0, true_cfg_scale=2.0)
    flux_rows = [
        trace_case(
            flux_backend,
            {"case_id": role, "role": role, "allowed": True, "prompt": "red circle", "family": "red", "seed": seed},
            flux_settings,
            {},
            tmp_path / "flux_cfg_inputs",
            fixture=False,
        )
        for role, seed in [("target", 51), ("matched", 52)]
    ]
    base_reg = next(
        r for r in flux_rows[0]["regions"]
        if r["module"] == "transformer.transformer_blocks.0" and r.get("directional")
    )
    unit = torch.tensor(base_reg["directional"], dtype=torch.float32)
    unit = (unit / unit.norm().clamp_min(1e-12)).tolist()
    common = {
        **{
            k: base_reg[k]
            for k in ("module", "block", "stream", "noise_interval", "directional_layout")
        },
        "direction": unit,
        "design": "same_prompt_pairs",
        "evidence": "Associated subspace",
        "development_effect": 1.0,
    }
    cfg_cand = {**common, "feature": "cfg_delta"}
    dir_cand = {**common, "feature": "directional"}

    # Tied FLUX candidates at the same (module, noise_interval) must select "directional" over "cfg_delta"
    assert causal._candidates({"subspaces": [cfg_cand, dir_cand]}, "transformer.") == [dir_cand]

    # Direct cond-first sequential CFG intervention with feature="cfg_delta" must fail loudly
    hooks = causal._TrialHooks(flux_backend, cfg_cand, flux_settings, {}, transfer_mode="subspace")
    with pytest.raises(ValueError, match="cond precedes uncond"):
        hooks.run(flux_rows[0], "donor", 17)
    assert "step" not in vars(flux_backend.pipe.scheduler)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in flux_backend.denoiser.modules())

    trial = causal._experiment(
        flux_backend,
        cfg_cand,
        flux_rows,
        flux_settings,
        {},
        tmp_path / "flux_cfg_out",
        17,
        2,
        {},
        "flux cfg_delta",
    )
    assert trial["evidence"] == causal.UNKNOWN
    assert "cond precedes uncond" in trial["reason"]


@pytest.mark.parametrize("model_max_length", [1_000_000, 512])
def test_runtime_token_masking_for_long_t5_tokenizer(tmp_path, model_max_length):
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "circle": 3, "square": 4}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    tok_obj.post_processor = TemplateProcessing(
        single="$A </s>",
        special_tokens=[("</s>", 1)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_max_length=model_max_length,
    )

    class T5LikeEncoder(torch.nn.Module):
        def forward(self, input_ids):
            # Embed token IDs deterministically without pooling pad tokens into content tokens
            emb = torch.zeros((*input_ids.shape, 16), dtype=torch.float32)
            emb[..., 0] = (input_ids == 3).float() * 2.0 + (input_ids == 4).float() * 0.5
            emb[..., 1] = 1.0
            return (emb,)

    class MaskedAttn2(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_v = torch.nn.Linear(16, 16, bias=False)
            with torch.no_grad():
                self.to_v.weight.copy_(torch.eye(16))

        def forward(self, encoder_hidden_states):
            return self.to_v(encoder_hidden_states)

    class MaskedBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn2 = MaskedAttn2()

        def forward(self, hidden_states, encoder_hidden_states):
            v = self.attn2(encoder_hidden_states)
            return hidden_states + 0.05 * v[:, :1, :].mean(dim=1).view(hidden_states.shape[0], 16, 1, 1)

    class MaskedTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(in_channels=16, sample_size=4)
            self.transformer_blocks = torch.nn.ModuleList([MaskedBlock()])

        def forward(self, hidden_states, timestep, encoder_hidden_states):
            h = self.transformer_blocks[0](hidden_states, encoder_hidden_states)
            return (h * 0.25 + 0.01 * timestep.reshape(-1, 1, 1, 1),)

    class DummyVAE(torch.nn.Module):
        def decode(self, latents):
            return (torch.sigmoid(latents[:, :3]),)

    class PixArtAlphaPipeline:
        def __init__(self):
            self.vae_scale_factor = 4
            self.default_sample_size = 4
            self.tokenizer = tokenizer
            self.text_encoder = T5LikeEncoder()
            self.transformer = MaskedTransformer()
            self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=100)
            self.vae = DummyVAE()
            self.pad_poison = 0.0

        def __call__(
            self,
            prompt,
            height=16,
            width=16,
            num_inference_steps=2,
            guidance_scale=2.0,
            generator=None,
            latents=None,
            output_type="np",
        ):
            cond_ids = self.tokenizer(prompt, padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
            uncond_ids = self.tokenizer("", padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
            cond_emb = self.text_encoder(cond_ids)[0].clone()
            uncond_emb = self.text_encoder(uncond_ids)[0].clone()
            # Inject large pad/special-token poison on indices 1..15 (index 0 is content "circle")
            cond_emb[:, 1:, 0] = self.pad_poison
            emb = torch.cat([uncond_emb, cond_emb], dim=0)
            self.scheduler.set_timesteps(num_inference_steps)
            z = latents.clone()
            for t in self.scheduler.timesteps:
                pred = self.transformer(torch.cat([z, z], dim=0), t.expand(2), emb)[0]
                pu, pc = pred.chunk(2)
                z = self.scheduler.step(pu + guidance_scale * (pc - pu), t, z, return_dict=False)[0]
            img = self.vae.decode(z)[0].permute(0, 2, 3, 1).detach().numpy()
            return SimpleNamespace(images=img, nsfw_content_detected=None)

    pipe = PixArtAlphaPipeline()
    backend = NativeBackend(pipe, "pixart-alpha", {"checkpoint": "t5-pixart", "revision": "v1"}, "cpu", torch.float32)
    settings = dict(steps=2, width=16, height=16, guidance_scale=2.0)

    pipe.pad_poison = 1000.0
    donor_row = trace_case(
        backend,
        {"case_id": "d", "role": "target", "allowed": True, "prompt": "circle", "family": "circle", "seed": 71},
        settings,
        {},
        tmp_path / f"t5_{model_max_length}_d",
        fixture=False,
    )
    pipe.pad_poison = -1000.0
    recv_row = trace_case(
        backend,
        {"case_id": "r", "role": "matched", "allowed": True, "prompt": "circle", "family": "circle", "seed": 72},
        settings,
        {},
        tmp_path / f"t5_{model_max_length}_r",
        fixture=False,
    )
    reg = next(
        r for r in donor_row["regions"]
        if r["module"] == "transformer.transformer_blocks.0.attn2.to_v" and "/token_masked" in r["directional_layout"]
    )
    u_hat = torch.zeros(16, dtype=torch.float32)
    u_hat[0] = 1.0
    site = {
        **{k: reg[k] for k in ("module", "block", "stream", "noise_interval", "directional_layout")},
        "feature": "directional",
        "direction": u_hat.tolist(),
    }

    hooks = causal._TrialHooks(backend, site, settings, {}, transfer_mode="subspace")
    pipe.pad_poison = 1000.0
    hooks.run(donor_row, "donor", 17)
    assert hooks.saved
    # Content token at index 0 has channel 0 == 2.0 while pad/EOS indices 1..15 carry +1000.0;
    # runtime token masking must isolate index 0 so saved channel 0 is 2.0 (NOT diluted by 1000.0).
    for cached in hooks.saved.values():
        assert cached.shape == (16,)
        assert cached[0].item() == pytest.approx(2.0, abs=1e-5)

    pipe.pad_poison = -1000.0
    _, t_measured = hooks.run(recv_row, "transfer", 19)
    # Content tokens match (both 2.0 at channel 0), so alpha along u_hat must be 0 despite ±1000.0 pad poison
    assert all(norm == pytest.approx(0.0, abs=1e-5) for norm in t_measured.values())


def test_causal_validates_checkpoint_diff_provenance_and_dotless_site(tmp_path):
    torch.set_num_threads(1)
    base_pipe = tiny_pipeline("unet")
    tgt_pipe = copy.deepcopy(base_pipe)
    base_backend = NativeBackend(
        base_pipe, "unet", {"checkpoint": "tiny-base", "revision": "b0"}, "cpu", torch.float32
    )
    tgt_backend = NativeBackend(
        tgt_pipe, "unet", {"checkpoint": "tiny-tgt", "revision": "t1"}, "cpu", torch.float32
    )
    settings = {"steps": 2, "width": 8, "height": 8, "guidance_scale": 2.0}
    cases = [
        {"case_id": "c-t", "family": "shape", "prompt": "circle", "seed": 7, "allowed": True, "role": "target", "review": None},
    ]
    cap_dir = tmp_path / "cap"
    runs = [trace_case(tgt_backend, c, settings, {}, cap_dir, fixture=False) for c in cases]
    trace_path = cap_dir / "trace.json"
    comp_path = cap_dir / "comparison.json"
    trace_doc = {
        "schema_version": SCHEMA,
        "validation_kind": "checkpoint",
        "model": tgt_backend.metadata,
        "inventory": tgt_backend.inventory(),
        "code": {"git_head": "test"},
        "settings": settings,
        "filters": {},
        "input_sha256": "0" * 64,
        "runs": runs,
    }
    atomic_write(trace_path, json_bytes(trace_doc))
    trace_sha = file_hash(trace_path)
    comp_doc = compare_runs(runs, hypothesis_scope="architectural", backend="unet")
    comp_doc.update(
        schema_version=SCHEMA,
        trace_sha256=trace_sha,
        code={"git_head": "test"},
        reviews_sha256=None,
        case_results=[{"case_id": r["case_id"], "role": r["role"], "review": None, "review_status": "missing", "outcomes": r["outcomes"]} for r in runs],
    )
    atomic_write(comp_path, json_bytes(comp_doc))

    valid_diff = {
        "schema_version": 1,
        "trace_sha256": trace_sha,
        "target_model": dict(tgt_backend.metadata),
        "baseline_model": dict(base_backend.metadata),
        "weight_diffs": [],
        "trajectory_diffs": [],
        "component_diffs": [],
    }
    bad_sha_diff = {**valid_diff, "trace_sha256": "0" * 64}
    with pytest.raises(ValueError, match="trace"):
        causal.run_causal(
            trace_path,
            comp_path,
            tmp_path / "c_bad_sha",
            model=tgt_backend,
            baseline=base_backend,
            allow_unreviewed_diff=True,
            checkpoint_diff=bad_sha_diff,
        )

    bad_target_diff = copy.deepcopy(valid_diff)
    bad_target_diff["target_model"]["checkpoint"] = "other-target"
    with pytest.raises(ValueError, match="target_model"):
        causal.run_causal(
            trace_path,
            comp_path,
            tmp_path / "c_bad_tgt",
            model=tgt_backend,
            baseline=base_backend,
            allow_unreviewed_diff=True,
            checkpoint_diff=bad_target_diff,
        )

    bad_base_diff = copy.deepcopy(valid_diff)
    bad_base_diff["baseline_model"]["revision"] = "wrong-base-rev"
    with pytest.raises(ValueError, match="baseline_model"):
        causal.run_causal(
            trace_path,
            comp_path,
            tmp_path / "c_bad_base",
            model=tgt_backend,
            baseline=base_backend,
            allow_unreviewed_diff=True,
            checkpoint_diff=bad_base_diff,
        )

    # Dotless module path must raise ValueError cleanly and be handled by _experiment.
    dotless_site = {
        "module": "unet",
        "block": "unet",
        "stream": "model_prediction",
        "noise_interval": "middle [1/3,2/3)",
        "feature": "directional",
    }
    with pytest.raises(ValueError, match="dotted"):
        causal._TrialHooks(tgt_backend, dotless_site, settings, {})
    dotless_trial = causal._experiment(
        tgt_backend,
        dotless_site,
        [runs[0], runs[0]],
        settings,
        {},
        tmp_path / "dotless_exp",
        17,
        1,
        {},
        trace_sha,
    )
    assert dotless_trial["evidence"] == causal.UNKNOWN
    assert "dotted" in dotless_trial["reason"]
