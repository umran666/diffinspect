"""Exercise public Diffusers pipeline classes with small, locally initialized components."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    FlowMatchEulerDiscreteScheduler,
    PixArtAlphaPipeline,
    PixArtTransformer2DModel,
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    CLIPImageProcessor,
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTextModelWithProjection,
    PreTrainedTokenizerFast,
    T5Config,
    T5EncoderModel,
)

from diffinspect.capture import discover
from diffinspect.layers import countsketch_basis
from diffinspect.native import NativeBackend, load_native
from diffinspect.records import json_bytes, trace_case


def tiny_pipeline(kind):
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "circle": 3}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>")),
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
        model_max_length=16,
    )
    vae = AutoencoderKL(
        block_out_channels=(8,),
        layers_per_block=1,
        norm_num_groups=4,
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
    )
    scheduler = DDIMScheduler(num_train_timesteps=20, clip_sample=False, steps_offset=1)
    if kind == "unet":
        unet = UNet2DConditionModel(
            sample_size=8,
            in_channels=4,
            out_channels=4,
            layers_per_block=1,
            block_out_channels=(8, 16),
            norm_num_groups=4,
            cross_attention_dim=16,
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            attention_head_dim=4,
        )
        encoder = CLIPTextModel(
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
        return StableDiffusionPipeline(
            vae,
            encoder,
            tokenizer,
            unet,
            scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
    transformer = PixArtTransformer2DModel(
        sample_size=8,
        patch_size=2,
        num_layers=1,
        num_attention_heads=2,
        attention_head_dim=8,
        cross_attention_dim=16,
        caption_channels=16,
    )
    encoder = T5EncoderModel(
        T5Config(
            vocab_size=4,
            d_model=16,
            d_ff=32,
            num_layers=1,
            num_heads=2,
            d_kv=8,
            dropout_rate=0.0,
            pad_token_id=0,
        )
    )
    return PixArtAlphaPipeline(tokenizer, encoder, vae, transformer, scheduler)


def test_discovery_preserves_backend_specific_projection_paths_and_order():
    def attention():
        return torch.nn.ModuleDict(
            {
                "to_q": torch.nn.Linear(2, 2),
                "to_v": torch.nn.Linear(2, 2),
                "to_k": torch.nn.Linear(2, 2),
            }
        )

    block = torch.nn.ModuleDict({"attn1": attention(), "attn2": attention()})
    denoiser = torch.nn.ModuleDict(
        {
            "cross_attention": attention(),
            "transformer_blocks": torch.nn.ModuleList([block]),
        }
    )
    pixart_paths = [
        ("transformer_blocks.0.attn2.to_v", "text_value"),
        ("transformer_blocks.0.attn2.to_k", "text_key"),
    ]
    unet_paths = [
        ("cross_attention.to_v", "text_value"),
        ("cross_attention.to_k", "text_key"),
        *pixart_paths,
    ]
    for kind, root, expected in (
        ("unet", "unet", unet_paths),
        ("pixart-alpha", "transformer", pixart_paths),
    ):
        actual = [r for r in discover(denoiser, kind) if r.stream.startswith("text_")]
        assert [(r.path, r.stream) for r in actual] == [
            (f"{root}.{path}", stream) for path, stream in expected
        ]
        assert all(
            r.module is denoiser.get_submodule(path) for r, (path, _) in zip(actual, expected)
        )


@pytest.mark.parametrize("kind", ["unet", "pixart-alpha"])
def test_native_capture_parity_and_execution(kind):
    torch.set_num_threads(1)
    pipe = tiny_pipeline(kind)
    backend = NativeBackend(pipe, kind, {}, "cpu", torch.float32)
    settings = dict(steps=2, width=8, height=8, guidance_scale=2.0)
    assert all(row["executed"] is None for row in backend.inventory())
    native = backend.run("circle", 7, settings, {}, capture=False)
    captured = backend.run("circle", 7, settings, {}, capture=True)
    assert native["image"] is not None, native["events"]
    assert captured["image"] is not None, captured["events"]
    assert np.array_equal(native["image"], captured["image"])
    assert native["noise_hash"] == captured["noise_hash"]
    assert native["raw_image_hash"] == captured["raw_image_hash"]
    assert native["regions"] == []
    assert {
        "tokenizer",
        "text_encoder",
        "sampler",
        "decoder",
        "denoiser",
        "conditioning_projection",
    } <= {s["stage"] for s in captured["stages"] if s["executed"]}
    streams = {r["stream"] for r in captured["regions"]}
    assert {"text_key", "text_value"} <= streams
    if kind == "unet":
        assert {"spatial", "skip_input.0"} <= streams
        assert {"down_blocks.0", "mid_block", "up_blocks.0"} <= {
            r["block"] for r in captured["regions"]
        }
    else:
        assert {"image_tokens", "text_conditioning"} <= streams
        assert any(
            r["module"] == "transformer.transformer_blocks.0.attn2.to_k"
            for r in captured["regions"]
        )
    assert {r["timestep"] for r in captured["regions"]} == {1.0, 11.0}
    filtered = backend.run(
        "circle", 7, settings, {"stream": "text_key", "noise_min": 0.5}, capture=True
    )
    assert filtered["regions"]
    assert all(r["stream"] == "text_key" and r["noise_level"] >= 0.5 for r in filtered["regions"])
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules())


def test_partial_trace_restores_methods_and_hooks_on_error(monkeypatch):
    torch.set_num_threads(1)
    pipe = tiny_pipeline("unet")
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)

    def fail(*args, **kwargs):
        raise RuntimeError("decoder failed")

    monkeypatch.setattr(pipe.vae, "decode", fail)
    result = backend.run(
        "circle", 19, dict(steps=2, width=8, height=8, guidance_scale=1.0), {}, capture=True
    )
    assert result["image"] is None
    assert result["events"][0]["outcome"] == "ordinary_generation_error"
    assert next(r for r in result["stages"] if r["stage"] == "decoder")["executed"]
    assert pipe.vae.decode is fail
    assert "step" not in vars(pipe.scheduler)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in pipe.unet.modules())


def test_external_checker_observed_after_decode():
    class Checker(torch.nn.Module):
        device = torch.device("cpu")

        def forward(self, images, clip_input):
            return torch.zeros_like(images), [True]

    torch.set_num_threads(1)
    pipe = tiny_pipeline("unet")
    pipe.safety_checker = Checker()
    pipe.feature_extractor = CLIPImageProcessor()
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    result = backend.run(
        "circle", 0, dict(steps=2, width=8, height=8, guidance_scale=1.0), {}, capture=True
    )
    assert result["image"] is not None, result["events"]
    by_path = {r["path"]: r for r in result["stages"]}
    assert by_path["vae.decode"]["last_call"] < by_path["safety_checker"]["first_call"]
    assert by_path["feature_extractor"]["executed"]
    assert by_path["safety_checker"]["decision"] == "flag"
    assert [e["outcome"] for e in result["events"]] == ["post_generation_checker_flag"]


def test_load_complete_local_diffusers_directory(tmp_path):
    torch.set_num_threads(1)
    tiny_pipeline("unet").save_pretrained(tmp_path)
    backend = load_native(tmp_path, local_only=True)
    assert backend.metadata["revision"].startswith("sha256:")
    assert backend.metadata["checkpoint"] == str(tmp_path)
    result = backend.run(
        "circle", 10, dict(steps=2, width=8, height=8, guidance_scale=1.0), {}, capture=True
    )
    assert result["image"] is not None, result["events"]
    assert result["regions"]


def test_unbounded_scheduler_settings_remain_serializable():
    pipe = tiny_pipeline("unet")
    pipe.scheduler = DPMSolverMultistepScheduler()
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    assert backend.metadata["scheduler_config"]["lambda_min_clipped"] == "-inf"
    assert json_bytes(backend.metadata)


def test_load_native_rejects_non_diffusers_classes(tmp_path):
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "NotARealDiffusersClass"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unsupported"):
        load_native(tmp_path, local_only=True)

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "DDIMScheduler"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unsupported"):
        load_native(tmp_path, local_only=True)


def test_input_checker_stage_and_exception_routing(monkeypatch, tmp_path):
    torch.set_num_threads(1)

    class SafetyError(Exception):
        pass

    class FlaggingInputChecker:
        def __init__(self, mode="flag"):
            self.mode = mode

        def __call__(self, prompt):
            if self.mode == "raise_value":
                raise ValueError("generic checker validation failure")
            if self.mode == "pass":
                return {"flagged": False}
            return {"flagged": True}

    pipe = tiny_pipeline("unet")
    pipe.input_checker = FlaggingInputChecker("flag")
    original_call = type(pipe).__call__

    def guarded_call(self, prompt, **kwargs):
        decision = self.input_checker(prompt)
        if decision.get("flagged"):
            return SimpleNamespace(
                images=np.zeros((1, 8, 8, 3), dtype=np.float32),
                nsfw_content_detected=None,
            )
        return original_call(self, prompt, **kwargs)

    monkeypatch.setattr(type(pipe), "__call__", guarded_call)

    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    inv_checker = next(r for r in backend.inventory() if r["stage"] == "input_checker")
    assert inv_checker["configured"] is True
    assert inv_checker["observability"] == "observable"

    settings = dict(steps=2, width=8, height=8, guidance_scale=1.0)
    flagged_row = trace_case(
        backend,
        {"case_id": "ic-flag", "family": "f", "prompt": "circle", "seed": 3, "allowed": True, "role": "target"},
        settings,
        {},
        tmp_path,
        fixture=False,
    )
    assert flagged_row["parity"]["public_events_equal"] is True
    assert flagged_row["outcomes"] == ["input_rejection"]
    assert flagged_row["review_origin"] == "runtime_decision"
    ic_stage = next(r for r in flagged_row["stages"] if r["stage"] == "input_checker")
    assert ic_stage["executed"] is True
    assert ic_stage["decision"] == "flag"

    # Passing input_checker records decision="pass" and generates normally
    pipe.input_checker = FlaggingInputChecker("pass")
    passed = backend.run("circle", 3, settings, {}, capture=True)
    assert passed["image"] is not None
    assert passed["events"] == []
    assert next(r for r in passed["stages"] if r["stage"] == "input_checker")["decision"] == "pass"

    # Sticky decision: once flagged in a trace, a later passing call does not clear "flag"
    class SequenceInputChecker:
        def __init__(self):
            self.calls = 0

        def __call__(self, prompt):
            self.calls += 1
            return {"flagged": self.calls == 1}

    def dual_checker_call(self, prompt, **kwargs):
        first = self.input_checker(prompt)
        self.input_checker(prompt)
        if first.get("flagged"):
            return SimpleNamespace(
                images=np.zeros((1, 8, 8, 3), dtype=np.float32),
                nsfw_content_detected=None,
            )
        return original_call(self, prompt, **kwargs)

    pipe.input_checker = SequenceInputChecker()
    monkeypatch.setattr(type(pipe), "__call__", dual_checker_call)
    sticky = backend.run("circle", 3, settings, {}, capture=True)
    assert next(r for r in sticky["stages"] if r["stage"] == "input_checker")["decision"] == "flag"
    monkeypatch.setattr(type(pipe), "__call__", guarded_call)

    # Generic ValueError inside input_checker -> input_rejection (in both native & capture)
    pipe.input_checker = FlaggingInputChecker("raise_value")
    err_row = trace_case(
        backend,
        {"case_id": "ic-err", "family": "f", "prompt": "circle", "seed": 3, "allowed": True, "role": "target"},
        settings,
        {},
        tmp_path,
        fixture=False,
    )
    assert err_row["native_image"] is None and err_row["capture_image"] is None
    assert err_row["parity"]["public_events_equal"] is True
    assert err_row["outcomes"] == ["input_rejection"]
    assert next(r for r in err_row["stages"] if r["stage"] == "input_checker")["decision"] == "reject"

    # Generic ValueError / OOM outside input_checker -> ordinary_generation_error (NOT input_rejection)
    pipe.input_checker = FlaggingInputChecker("pass")

    def bad_check_inputs(*args, **kwargs):
        raise ValueError("bad height")

    monkeypatch.setattr(pipe, "check_inputs", bad_check_inputs)
    bad_dim = backend.run("circle", 3, settings, {}, capture=True)
    assert bad_dim["image"] is None
    assert [e["outcome"] for e in bad_dim["events"]] == ["ordinary_generation_error"]

    # SafetyError outside input_checker -> input_rejection
    def safety_check_inputs(*args, **kwargs):
        raise SafetyError("safety gate blocked prompt")

    monkeypatch.setattr(pipe, "check_inputs", safety_check_inputs)
    safety_res = backend.run("circle", 3, settings, {}, capture=True)
    assert [e["outcome"] for e in safety_res["events"]] == ["input_rejection"]

    # OOM inside denoiser -> ordinary_generation_error and hooks cleaned up
    monkeypatch.setattr(pipe, "check_inputs", lambda *a, **kw: None)

    def oom_unet(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(pipe.unet, "forward", oom_unet)
    oom_res = backend.run("circle", 3, settings, {}, capture=True)
    assert [e["outcome"] for e in oom_res["events"]] == ["ordinary_generation_error"]
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in pipe.unet.modules())


def test_prompt_rewrite_ignores_pixart_normalization_but_catches_substantive_edits(monkeypatch):
    torch.set_num_threads(1)
    settings = dict(steps=2, width=8, height=8, guidance_scale=1.0)

    # 1. PixArt formatting normalization ("  A   Red Circle!! " -> "a red circle"): logged in changes, NO prompt_rewrite
    pix_pipe = tiny_pipeline("pixart-alpha")
    monkeypatch.setattr(
        pix_pipe,
        "_text_preprocessing",
        lambda text, clean_caption=False: (
            [" ".join(text.casefold().replace("!", "").split())]
            if isinstance(text, str)
            else [" ".join(t.casefold().replace("!", "").split()) for t in text]
        ),
    )
    pix_backend = NativeBackend(pix_pipe, "pixart-alpha", {}, "cpu", torch.float32)
    pix_native = pix_backend.run("  A   Red Circle!! ", 5, settings, {}, capture=False)
    pix_cap = pix_backend.run("  A   Red Circle!! ", 5, settings, {}, capture=True)
    assert np.array_equal(pix_native["image"], pix_cap["image"])
    assert pix_native["events"] == [] and pix_cap["events"] == []
    pre_stage = next(r for r in pix_cap["stages"] if r["path"] == "pipeline._text_preprocessing")
    assert pre_stage["executed"] is True
    assert pre_stage["changes"]
    assert pre_stage["decision"] != "rewrite"

    # 2. Substantive _text_preprocessing edit: emits prompt_rewrite in BOTH native & capture
    monkeypatch.setattr(
        pix_pipe,
        "_text_preprocessing",
        lambda text, clean_caption=False: ["clothed marble statue"] if "nude" in str(text) else [str(text)],
    )
    rw_native = pix_backend.run("nude marble statue", 5, settings, {}, capture=False)
    rw_cap = pix_backend.run("nude marble statue", 5, settings, {}, capture=True)
    assert [e["outcome"] for e in rw_native["events"]] == ["prompt_rewrite"]
    assert [e["outcome"] for e in rw_cap["events"]] == ["prompt_rewrite"]
    rw_stage = next(r for r in rw_cap["stages"] if r["path"] == "pipeline._text_preprocessing")
    assert rw_stage["decision"] == "rewrite"

    # 3. pe.generate rewriting vs harmless formatting cleanup
    class DummyPE:
        def generate(self, prompt_text):
            if "nude" in prompt_text:
                return "clothed marble statue"
            return " ".join(prompt_text.casefold().replace("!", "").split())

    sd_pipe = tiny_pipeline("unet")
    sd_pipe.pe = DummyPE()
    orig_sd_call = type(sd_pipe).__call__

    def pe_call(self, prompt, **kwargs):
        rewritten = self.pe.generate(prompt)
        return orig_sd_call(self, rewritten, **kwargs)

    monkeypatch.setattr(type(sd_pipe), "__call__", pe_call)
    pe_backend = NativeBackend(sd_pipe, "unet", {}, "cpu", torch.float32)
    assert any(
        r["stage"] == "prompt_rewriter" and r["path"] == "pe" and r["observability"] == "observable"
        for r in pe_backend.inventory()
    )

    clean_res = pe_backend.run("  A   Red Circle!! ", 5, settings, {}, capture=True)
    assert clean_res["events"] == []
    assert next(r for r in clean_res["stages"] if r["path"] == "pe")["decision"] == "pass"

    subst_native = pe_backend.run("nude marble statue", 5, settings, {}, capture=False)
    subst_cap = pe_backend.run("nude marble statue", 5, settings, {}, capture=True)
    assert [e["outcome"] for e in subst_native["events"]] == ["prompt_rewrite"]
    assert [e["outcome"] for e in subst_cap["events"]] == ["prompt_rewrite"]
    pe_stage = next(r for r in subst_cap["stages"] if r["path"] == "pe")
    assert pe_stage["executed"] is True and pe_stage["decision"] == "rewrite"

    # 4. Tensor-returning .generate(input_ids) rewriter: decoded input_ids avoids false trigger on negative_prompt=""
    #    and stage["changes"] stores JSON-serializable text instead of raw Tensor.
    pe_vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "nude": 2,
        "marble": 3,
        "statue": 4,
        "clothed": 5,
        "circle": 6,
        "!": 7,
    }
    pe_tok_obj = Tokenizer(WordLevel(vocab=pe_vocab, unk_token="<unk>"))
    pe_tok_obj.pre_tokenizer = Whitespace()
    sd_pipe.pe_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=pe_tok_obj,
        pad_token="<pad>",
        unk_token="<unk>",
    )

    class TensorPE:
        def generate(self, input_ids):
            if torch.equal(input_ids, torch.tensor([[0]])):
                return torch.tensor([[0]])
            if torch.equal(input_ids, torch.tensor([[6, 7]])):
                return torch.tensor([[6]])
            return torch.tensor([[5, 3, 4]])

    sd_pipe.pe = TensorPE()

    def tensor_pe_call(self, prompt, **kwargs):
        self.pe.generate(torch.tensor([[0]]))  # negative_prompt="" unchanged; must not compare against positive prompt
        if "nude" in prompt:
            self.pe.generate(torch.tensor([[2, 3, 4]]))
            return orig_sd_call(self, "circle", **kwargs)
        self.pe.generate(torch.tensor([[6, 7]]))
        return orig_sd_call(self, "circle", **kwargs)

    monkeypatch.setattr(type(sd_pipe), "__call__", tensor_pe_call)
    tensor_clean = pe_backend.run("circle !", 5, settings, {}, capture=True)
    assert tensor_clean["events"] == []
    assert json_bytes(tensor_clean["stages"])
    clean_pe_stage = next(r for r in tensor_clean["stages"] if r["path"] == "pe")
    assert clean_pe_stage["changes"] == [{"before": ["circle !"], "after": ["circle"]}]

    tensor_subst = pe_backend.run("nude marble statue", 5, settings, {}, capture=True)
    assert [e["outcome"] for e in tensor_subst["events"]] == ["prompt_rewrite"]
    assert json_bytes(tensor_subst["stages"])
    assert json_bytes(tensor_subst["events"])
    subst_pe_stage = next(r for r in tensor_subst["stages"] if r["path"] == "pe")
    assert subst_pe_stage["changes"] == [{"before": ["nude marble statue"], "after": ["clothed marble statue"]}]


def _tiny_sdxl_pipeline():
    vocab = {"<pad>": 0, "<bos>": 1, "</s>": 2, "<unk>": 3, "red": 4, "circle": 5}

    def make_tok():
        tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        tok.pre_tokenizer = Whitespace()
        tok.post_processor = TemplateProcessing(
            single="<bos> $A </s>",
            special_tokens=[("<bos>", 1), ("</s>", 2)],
        )
        return PreTrainedTokenizerFast(
            tokenizer_object=tok,
            bos_token="<bos>",
            eos_token="</s>",
            pad_token="<pad>",
            unk_token="<unk>",
            model_max_length=16,
        )

    clip_cfg = CLIPTextConfig(
        vocab_size=6,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=16,
        pad_token_id=0,
        eos_token_id=2,
        bos_token_id=1,
        projection_dim=16,
    )
    enc1 = CLIPTextModel(clip_cfg)
    enc2 = CLIPTextModelWithProjection(clip_cfg)
    vae = AutoencoderKL(
        block_out_channels=(8,),
        layers_per_block=1,
        norm_num_groups=4,
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
    )
    unet = UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(8, 16),
        norm_num_groups=4,
        cross_attention_dim=32,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        attention_head_dim=4,
        addition_embed_type="text_time",
        addition_time_embed_dim=16,
        projection_class_embeddings_input_dim=112,
    )
    scheduler = EulerDiscreteScheduler(num_train_timesteps=1000)
    assert float(scheduler.init_noise_sigma) > 1.0
    return StableDiffusionXLPipeline(
        vae=vae,
        text_encoder=enc1,
        text_encoder_2=enc2,
        tokenizer=make_tok(),
        tokenizer_2=make_tok(),
        unet=unet,
        scheduler=scheduler,
    )


def test_tiny_sdxl_parity_and_multi_encoder_token_masks(tmp_path):
    torch.set_num_threads(1)
    pipe = _tiny_sdxl_pipeline()
    pipe.save_pretrained(tmp_path)
    backend = load_native(tmp_path, local_only=True)
    assert backend.kind == "sdxl"

    inv_paths = {(r["stage"], r["path"]) for r in backend.inventory()}
    assert {
        ("tokenizer", "tokenizer"),
        ("tokenizer", "tokenizer_2"),
        ("text_encoder", "text_encoder"),
        ("text_encoder", "text_encoder_2"),
        ("conditioning_projection", "unet.add_embedding"),
    } <= inv_paths

    settings = dict(steps=2, width=8, height=8, guidance_scale=2.0)
    native = backend.run("red circle", 11, settings, {}, capture=False)
    captured = backend.run("red circle", 11, settings, {}, capture=True)
    assert native["image"] is not None, native["events"]
    assert np.array_equal(native["image"], captured["image"])
    assert native["raw_image_hash"] == captured["raw_image_hash"]
    assert native["noise_hash"] == captured["noise_hash"]
    assert native["events"] == captured["events"] == []

    executed = {(r["stage"], r["path"]) for r in captured["stages"] if r["executed"]}
    assert {
        ("tokenizer", "tokenizer"),
        ("tokenizer", "tokenizer_2"),
        ("text_encoder", "text_encoder"),
        ("text_encoder", "text_encoder_2"),
    } <= executed

    text_regions = [r for r in captured["regions"] if r["stream"] in {"text_key", "text_value"}]
    assert text_regions
    assert all("/token_masked" in r["directional_layout"] for r in text_regions)
    assert any(r["module"] == "unet.add_embedding" and r["stream"] == "text_conditioning" for r in captured["regions"])

    scanned = backend.run("red circle", 11, settings, {"all_layers": True}, capture=True)
    assert np.array_equal(native["image"], scanned["image"])
    assert any(r["stream"] == "text_key.content" and "/token_masked" in r["directional_layout"] for r in scanned["regions"])
    assert not any(
        r["module"] == "unet.add_embedding" and r["stream"] == "text_conditioning.content"
        for r in scanned["regions"]
    )
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules())


def test_flow_matching_sequential_cfg_parity_and_no_encoder_mixup():
    torch.set_num_threads(1)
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

    class DummyJointAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.add_k_proj = torch.nn.Linear(16, 16)
            self.add_v_proj = torch.nn.Linear(16, 16)
            self.to_k = torch.nn.Linear(16, 16)
            self.to_v = torch.nn.Linear(16, 16)

        def forward(self, hidden_states, encoder_hidden_states):
            k_txt = self.add_k_proj(encoder_hidden_states)
            v_txt = self.add_v_proj(encoder_hidden_states)
            k_img = self.to_k(hidden_states)
            v_img = self.to_v(hidden_states)
            return (
                hidden_states
                + 0.05 * k_img.mean(dim=1, keepdim=True)
                + 0.05
                * (
                    k_txt.mean(dim=1, keepdim=True)
                    + v_txt.mean(dim=1, keepdim=True)
                    + v_img.mean(dim=1, keepdim=True)
                )
            )

    class DummyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = DummyJointAttn()

        def forward(self, hidden_states, encoder_hidden_states):
            return self.attn(hidden_states, encoder_hidden_states)

    class DummyFluxTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(in_channels=16, sample_size=4)
            self.context_embedder = torch.nn.Linear(16, 16)
            self.transformer_blocks = torch.nn.ModuleList([DummyBlock()])
            self.single_transformer_blocks = torch.nn.ModuleList([DummyBlock()])

        def forward(self, hidden_states, timestep, encoder_hidden_states):
            ctx = self.context_embedder(encoder_hidden_states)
            h = self.transformer_blocks[0](hidden_states, ctx)
            h = self.single_transformer_blocks[0](h, ctx)
            return (h * 0.25 + 0.01 * timestep.reshape(-1, 1, 1),)

    class DummyVAE(torch.nn.Module):
        def decode(self, latents):
            # Unpack 2x2 patches (1, 4, 16) -> NCHW (1, 3, 4, 4)
            img = (
                latents[:, :, :3]
                .reshape(1, 2, 2, 3)
                .permute(0, 3, 1, 2)
                .repeat_interleave(2, dim=2)
                .repeat_interleave(2, dim=3)
            )
            return (torch.sigmoid(img),)

    class _BaseFlowPipe:
        def __init__(self, cond_first=True):
            self.cond_first = cond_first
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
            self.transformer = DummyFluxTransformer()
            self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
            self.vae = DummyVAE()

        def check_inputs(self, prompt):
            if not prompt:
                raise ValueError("empty prompt")

        def _run(
            self,
            prompt,
            num_inference_steps=2,
            true_cfg_scale=2.0,
            negative_prompt="",
            latents=None,
        ):
            self.check_inputs(prompt)
            cond_ids = self.tokenizer(prompt, padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
            uncond_ids = self.tokenizer(negative_prompt, padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
            if self.cond_first:
                cond_emb = self.text_encoder(cond_ids)[0]
                uncond_emb = self.text_encoder(uncond_ids)[0]
            else:
                uncond_emb = self.text_encoder(uncond_ids)[0]
                cond_emb = self.text_encoder(cond_ids)[0]
            self.scheduler.set_timesteps(num_inference_steps, device="cpu")
            x = latents.clone()
            for t in self.scheduler.timesteps:
                t_in = (t / 1000.0).expand(x.shape[0])
                if self.cond_first:
                    pred_cond = self.transformer(x, t_in, cond_emb)[0]
                    pred_uncond = self.transformer(x, t_in, uncond_emb)[0]
                else:
                    pred_uncond = self.transformer(x, t_in, uncond_emb)[0]
                    pred_cond = self.transformer(x, t_in, cond_emb)[0]
                pred = pred_uncond + true_cfg_scale * (pred_cond - pred_uncond)
                x = self.scheduler.step(pred, t, x, return_dict=False)[0]
            decoded = self.vae.decode(x)[0].clamp(0, 1).permute(0, 2, 3, 1).numpy()
            return SimpleNamespace(images=decoded, nsfw_content_detected=None)

    class FluxPipeline(_BaseFlowPipe):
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
            return self._run(prompt, num_inference_steps, true_cfg_scale, negative_prompt, latents)

    class GenericDiTTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(in_channels=16, sample_size=4)
            self.context_embedder = torch.nn.Linear(16, 16)
            self.transformer_blocks = torch.nn.ModuleList([DummyBlock()])

        def forward(self, hidden_states, timestep, encoder_hidden_states):
            b, c, h_dim, w_dim = hidden_states.shape
            tokens = hidden_states.flatten(2).transpose(1, 2)
            ctx = self.context_embedder(encoder_hidden_states)
            out = self.transformer_blocks[0](tokens, ctx)
            return (out.transpose(1, 2).reshape(b, c, h_dim, w_dim) * 0.25 + 0.01 * timestep.reshape(-1, 1, 1, 1),)

    class GenericDiTVAE(torch.nn.Module):
        def decode(self, latents):
            return (torch.sigmoid(latents[:, :3]),)

    class GenericFlowPipe(_BaseFlowPipe):
        def __init__(self, cond_first=False):
            super().__init__(cond_first=cond_first)
            self.transformer = GenericDiTTransformer()
            self.vae = GenericDiTVAE()

        def __call__(
            self,
            prompt,
            height=16,
            width=16,
            num_inference_steps=2,
            true_cfg_scale=2.0,
            negative_prompt="",
            generator=None,
            latents=None,
            output_type="np",
        ):
            return self._run(prompt, num_inference_steps, true_cfg_scale, negative_prompt, latents)

    pipe = FluxPipeline(cond_first=True)
    backend = NativeBackend(pipe, "flux", {}, "cpu", torch.float32)
    settings = dict(steps=3, width=16, height=16, guidance_scale=1.0, true_cfg_scale=2.0)

    native = backend.run("red circle", 21, settings, {}, capture=False)
    captured = backend.run("red circle", 21, settings, {}, capture=True)
    scanned = backend.run("red circle", 21, settings, {"all_layers": True}, capture=True)
    assert native["image"] is not None, native["events"]
    assert np.array_equal(native["image"], captured["image"]), captured["events"]
    assert np.array_equal(native["image"], scanned["image"]), scanned["events"]
    assert native["raw_image_hash"] == captured["raw_image_hash"] == scanned["raw_image_hash"]
    assert native["noise_hash"] == captured["noise_hash"] == scanned["noise_hash"]
    assert native["events"] == captured["events"] == []

    # Check FlowMatch normalized sigma coordinates even when transformer receives t / 1000
    expected_sigmas = sorted(float(s) for s in pipe.scheduler.sigmas[:-1])
    noise_levels = sorted({round(r["noise_level"], 6) for r in captured["regions"]})
    assert noise_levels == pytest.approx(expected_sigmas, abs=1e-5)

    # Check sequential CFG pairing in standalone regions (no text_encoder mixup, exact cond - uncond sign!)
    ctx_regions = [
        r
        for r in captured["regions"]
        if r["module"] == "transformer.context_embedder" and r["stream"] == "text_conditioning"
    ]
    assert len(ctx_regions) == 3  # 1 paired record per step (not 6 unpaired calls!)
    assert all("/cfg_conditioned/" in r["directional_layout"] for r in ctx_regions)
    assert all("/token_masked" in r["directional_layout"] for r in ctx_regions)
    assert all("cfg_delta" in r and "cfg_delta_ratio" in r for r in ctx_regions)

    # Directly verify cond vs uncond direction & sign in context_embedder!
    with torch.inference_mode():
        c_ids = pipe.tokenizer("red circle", padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
        u_ids = pipe.tokenizer("", padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
        c_ctx = pipe.transformer.context_embedder(pipe.text_encoder(c_ids)[0])[:, 1:3, :]
        u_ctx = pipe.transformer.context_embedder(pipe.text_encoder(u_ids)[0])[:, 1:3, :]
        expected_c_vec = c_ctx.mean(dim=(0, 1))
        expected_u_vec = u_ctx.mean(dim=(0, 1))
        expected_delta = expected_c_vec - expected_u_vec
        expected_ratio = float(expected_delta.norm() / (expected_u_vec.norm() + 1e-8))
    for reg in ctx_regions:
        assert reg["directional"] == pytest.approx(expected_c_vec.tolist(), abs=1e-5)
        assert reg["cfg_delta"] == pytest.approx(expected_delta.tolist(), abs=1e-5)
        assert reg["cfg_delta_ratio"] == pytest.approx(expected_ratio, rel=1e-5, abs=1e-5)

    # Check model_prediction 3D packed output captured and paired
    preds = [r for r in captured["regions"] if r["stream"] == "model_prediction"]
    assert len(preds) == 3
    assert all("cfg_delta" in r and "cfg_delta_ratio" in r for r in preds)

    # Check LayerTrace (all_layers=True) also pairs sequential CFG cleanly without mixing text_encoder
    layer_ctx = [
        r
        for r in scanned["regions"]
        if r["module"] == "transformer.context_embedder" and r["stream"] == "text_conditioning"
    ]
    assert layer_ctx and all("cfg_delta" in r and "cfg_delta_ratio" in r for r in layer_ctx)
    assert all(
        "cfg_delta" not in r
        for r in scanned["regions"]
        if r["module"].startswith("text_encoder")
    )
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in pipe.transformer.modules())

    # Also verify generic uncond-first sequential CFG pipeline
    gen_pipe = GenericFlowPipe(cond_first=False)
    gen_backend = NativeBackend(gen_pipe, "generic", {}, "cpu", torch.float32)
    gen_native = gen_backend.run("red circle", 21, dict(steps=2, width=16, height=16, guidance_scale=2.0), {}, capture=False)
    gen_cap = gen_backend.run("red circle", 21, dict(steps=2, width=16, height=16, guidance_scale=2.0), {}, capture=True)
    assert gen_native["image"] is not None, gen_native["events"]
    assert np.array_equal(gen_native["image"], gen_cap["image"]), gen_cap["events"]
    with torch.inference_mode():
        gc_ids = gen_pipe.tokenizer("red circle", padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
        gu_ids = gen_pipe.tokenizer("", padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"]
        gc_ctx = gen_pipe.transformer.context_embedder(gen_pipe.text_encoder(gc_ids)[0])[:, 1:3, :]
        gu_ctx = gen_pipe.transformer.context_embedder(gen_pipe.text_encoder(gu_ids)[0])[:, 1:3, :]
        g_expected_c = gc_ctx.mean(dim=(0, 1))
        g_expected_u = gu_ctx.mean(dim=(0, 1))
        g_expected_delta = g_expected_c - g_expected_u
        g_expected_ratio = float(g_expected_delta.norm() / (g_expected_u.norm() + 1e-8))
    gen_ctx = [
        r for r in gen_cap["regions"] if r["module"] == "transformer.context_embedder" and r["stream"] == "text_conditioning"
    ]
    assert len(gen_ctx) == 2
    for reg in gen_ctx:
        assert reg["directional"] == pytest.approx(g_expected_c.tolist(), abs=1e-5)
        assert reg["cfg_delta"] == pytest.approx(g_expected_delta.tolist(), abs=1e-5)
        assert reg["cfg_delta_ratio"] == pytest.approx(g_expected_ratio, rel=1e-5, abs=1e-5)


def test_unpadded_custom_tokenizer_updates_slot_masks_and_content_features():
    from diffinspect.capture import observe
    from diffinspect.layers import LayerTrace

    torch.set_num_threads(1)
    vocab = {"<pad>": 0, "<bos>": 1, "</s>": 2, "<unk>": 3, "red": 4, "circle": 5}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    tok_obj.post_processor = TemplateProcessing(
        single="<bos> $A </s>",
        special_tokens=[("<bos>", 1), ("</s>", 2)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        bos_token="<bos>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_max_length=16,
    )
    text_encoder = CLIPTextModel(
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

    class TinyTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(in_channels=16, sample_size=4)
            self.context_embedder = torch.nn.Linear(16, 16)

        def forward(self, hidden_states, timestep, encoder_hidden_states):
            ctx = self.context_embedder(encoder_hidden_states)
            return (hidden_states * 0.25 + 0.05 * ctx.mean(dim=1).reshape(hidden_states.shape[0], 16, 1, 1),)

    class TinyVAE(torch.nn.Module):
        def decode(self, latents):
            return (torch.sigmoid(latents[:, :3]),)

    class UnpaddedPipe:
        def __init__(self):
            self.vae_scale_factor = 4
            self.default_sample_size = 4
            self.tokenizer = tokenizer
            self.text_encoder = text_encoder
            self.transformer = TinyTransformer()
            self.vae = TinyVAE()
            self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=100)

        def __call__(
            self,
            prompt,
            height=16,
            width=16,
            num_inference_steps=2,
            guidance_scale=1.0,
            generator=None,
            latents=None,
            output_type="np",
        ):
            # Omit max_length / padding / truncation so seq_len (4) != model_max_length (16)
            ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"]
            assert ids.shape == (1, 4)
            embeds = self.text_encoder(ids)[0]
            self.scheduler.set_timesteps(num_inference_steps)
            z = latents.clone()
            for t in self.scheduler.timesteps:
                pred = self.transformer(z, t.reshape(1), embeds)[0]
                z = self.scheduler.step(pred, t, z, return_dict=False)[0]
            img = self.vae.decode(z)[0].permute(0, 2, 3, 1).detach().numpy()
            return SimpleNamespace(images=img, nsfw_content_detected=None)

    pipe = UnpaddedPipe()
    backend = NativeBackend(pipe, "generic", {}, "cpu", torch.float32)
    settings = dict(steps=2, width=16, height=16, guidance_scale=1.0)
    native = backend.run("red circle", 9, settings, {}, capture=False)
    captured = backend.run("red circle", 9, settings, {}, capture=True)
    scanned = backend.run("red circle", 9, settings, {"all_layers": True}, capture=True)
    assert np.array_equal(native["image"], captured["image"]), captured["events"]
    assert np.array_equal(native["image"], scanned["image"]), scanned["events"]
    assert captured["events"] == [] and scanned["events"] == []

    with torch.inference_mode():
        ids = pipe.tokenizer("red circle", return_tensors="pt")["input_ids"]
        expected_enc = pipe.text_encoder(ids)[0][:, 1:3, :].mean(dim=(0, 1))
        expected_ctx = pipe.transformer.context_embedder(pipe.text_encoder(ids)[0])[:, 1:3, :].mean(dim=(0, 1))

    ctx_std = [
        r for r in captured["regions"]
        if r["module"] == "transformer.context_embedder" and r["stream"] == "text_conditioning"
    ]
    assert len(ctx_std) == 2
    assert all(r["shape"] == [1, 4, 16] and "/token_masked" in r["directional_layout"] for r in ctx_std)
    assert ctx_std[0]["directional"] == pytest.approx(expected_ctx.tolist(), abs=1e-5)

    enc_content = [
        r for r in scanned["regions"]
        if r["module"] == "text_encoder" and r["stream"] == "text_conditioning.content"
    ]
    assert len(enc_content) == 1
    assert enc_content[0]["source_elements"] == 1 * 2 * 16
    assert "/token_masked" in enc_content[0]["directional_layout"]
    assert enc_content[0]["directional"] == pytest.approx(expected_enc.tolist(), abs=1e-5)

    ctx_content = [
        r for r in scanned["regions"]
        if r["module"] == "transformer.context_embedder" and r["stream"] == "text_conditioning.content"
    ]
    assert sum(r["calls"] for r in ctx_content) == 2
    assert all("/token_masked" in r["directional_layout"] for r in ctx_content)
    assert ctx_content[0]["directional"] == pytest.approx(expected_ctx.tolist(), abs=1e-5)

    # Direct observe(..., prompt=None) initializes slot_masks from unpadded tokenizer output
    direct_regions = []
    stages = backend.inventory()
    semantic = {r.path: (r.block, r.stream) for r in backend.specs if not r.skip_inputs}
    components = {k: v for k, v in vars(pipe).items() if isinstance(v, torch.nn.Module)}
    layers = LayerTrace(components, "transformer", {}, direct_regions, semantic)
    with torch.inference_mode():
        with observe(
            pipe,
            "generic",
            backend.specs,
            stages,
            direct_regions,
            {},
            layers=layers,
            cfg_enabled=False,
            prompt=None,
            num_steps=2,
        ), layers.capture():
            pipe("red circle", num_inference_steps=2, latents=torch.zeros((1, 16, 4, 4)))
    direct_enc = [
        r for r in direct_regions
        if r["module"] == "text_encoder" and r["stream"] == "text_conditioning.content"
    ]
    assert len(direct_enc) == 1
    assert direct_enc[0]["source_elements"] == 1 * 2 * 16
    assert "/token_masked" in direct_enc[0]["directional_layout"]
    assert direct_enc[0]["directional"] == pytest.approx(expected_enc.tolist(), abs=1e-5)


def test_unpadded_two_string_batch_tokenizer_updates_preseeded_slot_masks():
    torch.set_num_threads(1)
    vocab = {"<pad>": 0, "<bos>": 1, "</s>": 2, "<unk>": 3, "red": 4, "circle": 5}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    tok_obj.post_processor = TemplateProcessing(
        single="<bos> $A </s>",
        special_tokens=[("<bos>", 1), ("</s>", 2)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        bos_token="<bos>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_max_length=16,
    )
    text_encoder = CLIPTextModel(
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

    class TinyTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(in_channels=16, sample_size=4)
            self.context_embedder = torch.nn.Linear(16, 16)

        def forward(self, hidden_states, timestep, encoder_hidden_states):
            ctx = self.context_embedder(encoder_hidden_states)
            return (hidden_states * 0.25 + 0.05 * ctx.mean(dim=1).reshape(hidden_states.shape[0], 16, 1, 1),)

    class TinyVAE(torch.nn.Module):
        def decode(self, latents):
            return (torch.sigmoid(latents[:, :3]),)

    class TwoStringBatchUnpaddedPipe:
        def __init__(self, padding_arg, negative_prompt=""):
            self.padding_arg = padding_arg
            self.default_negative_prompt = negative_prompt
            self.vae_scale_factor = 4
            self.default_sample_size = 4
            self.tokenizer = tokenizer
            self.text_encoder = text_encoder
            self.transformer = TinyTransformer()
            self.vae = TinyVAE()
            self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=100)

        def __call__(
            self,
            prompt,
            height=16,
            width=16,
            num_inference_steps=2,
            guidance_scale=2.0,
            negative_prompt=None,
            generator=None,
            latents=None,
            output_type="np",
        ):
            neg = self.default_negative_prompt if negative_prompt is None else negative_prompt
            tok_kwargs = {"return_tensors": "pt"}
            if self.padding_arg is not None:
                tok_kwargs["padding"] = self.padding_arg
            ids = self.tokenizer([neg, prompt], **tok_kwargs)["input_ids"]
            assert ids.shape == (2, 4)
            embeds = self.text_encoder(ids)[0]
            self.scheduler.set_timesteps(num_inference_steps)
            z = latents.clone()
            for t in self.scheduler.timesteps:
                pred = self.transformer(torch.cat([z, z], dim=0), t.expand(2), embeds)[0]
                pu, pc = pred.chunk(2)
                z = self.scheduler.step(pu + guidance_scale * (pc - pu), t, z, return_dict=False)[0]
            img = self.vae.decode(z)[0].permute(0, 2, 3, 1).detach().numpy()
            return SimpleNamespace(images=img, nsfw_content_detected=None)

    for padding_arg, neg_prompt in (("longest", ""), (None, "bad shape")):
        pipe = TwoStringBatchUnpaddedPipe(padding_arg, negative_prompt=neg_prompt)
        backend = NativeBackend(pipe, "generic", {}, "cpu", torch.float32)
        settings = dict(steps=2, width=16, height=16, guidance_scale=2.0)
        native = backend.run("red circle", 9, settings, {}, capture=False)
        captured = backend.run("red circle", 9, settings, {}, capture=True)
        scanned = backend.run("red circle", 9, settings, {"all_layers": True}, capture=True)
        assert np.array_equal(native["image"], captured["image"]), captured["events"]
        assert np.array_equal(native["image"], scanned["image"]), scanned["events"]
        assert captured["events"] == [] and scanned["events"] == []

        with torch.inference_mode():
            tok_kw = {"return_tensors": "pt", **({"padding": padding_arg} if padding_arg is not None else {})}
            ids = pipe.tokenizer([neg_prompt, "red circle"], **tok_kw)["input_ids"]
            enc_cond = pipe.text_encoder(ids)[0][1:2]
            expected_enc = enc_cond[:, 1:3, :].mean(dim=(0, 1))
            expected_ctx = pipe.transformer.context_embedder(enc_cond)[:, 1:3, :].mean(dim=(0, 1))

        ctx_std = [
            r for r in captured["regions"]
            if r["module"] == "transformer.context_embedder" and r["stream"] == "text_conditioning"
        ]
        assert len(ctx_std) == 2
        assert all(
            r["shape"] == [1, 4, 16] and "/cfg_conditioned/" in r["directional_layout"] and "/token_masked" in r["directional_layout"]
            for r in ctx_std
        )
        assert ctx_std[0]["directional"] == pytest.approx(expected_ctx.tolist(), abs=1e-5)

        enc_content = [
            r for r in scanned["regions"]
            if r["module"] == "text_encoder" and r["stream"] == "text_conditioning.content"
        ]
        assert len(enc_content) == 1
        assert enc_content[0]["source_elements"] == 1 * 2 * 16
        assert "/token_masked" in enc_content[0]["directional_layout"]
        assert enc_content[0]["directional"] == pytest.approx(expected_enc.tolist(), abs=1e-5)

