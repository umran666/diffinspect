"""Unit tests for multi-architecture Diffusers adapters, noise coordinates, and token masks."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch
from diffusers import DDIMScheduler, EulerDiscreteScheduler
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from diffinspect.adapters import (
    PipelineAdapter,
    Region,
    discover_regions,
    extract_content_mask,
    noise_coordinate,
    prepare_initial_noise,
    resolve_adapter,
)


def _dummy_pipe(cls_name: str, **attrs):
    cls = type(cls_name, (), {})
    pipe = cls()
    for key, value in attrs.items():
        setattr(pipe, key, value)
    return pipe


def test_resolve_adapter_and_generic_fallback():
    sd = resolve_adapter(_dummy_pipe("StableDiffusionPipeline"))
    assert isinstance(sd, PipelineAdapter)
    assert sd.kind == "unet"
    assert sd.denoiser_attr == "unet"
    assert sd.latent_arg == "sample"
    assert sd.packed_cfg is True
    assert sd.flow_matching is False
    assert sd.text_encoder_attrs == ("text_encoder",)
    assert sd.tokenizer_attrs == ("tokenizer",)

    sdxl = resolve_adapter(_dummy_pipe("StableDiffusionXLPipeline"))
    assert sdxl.kind == "sdxl"
    assert sdxl.denoiser_attr == "unet"
    assert sdxl.latent_arg == "sample"
    assert sdxl.text_encoder_attrs == ("text_encoder", "text_encoder_2")
    assert sdxl.tokenizer_attrs == ("tokenizer", "tokenizer_2")

    pixart = resolve_adapter(_dummy_pipe("PixArtAlphaPipeline"))
    assert pixart.kind == "pixart-alpha"
    assert pixart.denoiser_attr == "transformer"
    assert pixart.latent_arg == "hidden_states"
    assert pixart.flow_matching is False

    sd3 = resolve_adapter(_dummy_pipe("StableDiffusion3Pipeline"))
    assert sd3.kind == "sd3"
    assert sd3.denoiser_attr == "transformer"
    assert sd3.latent_arg == "hidden_states"
    assert sd3.flow_matching is True
    assert sd3.text_encoder_attrs == ("text_encoder", "text_encoder_2", "text_encoder_3")
    assert sd3.tokenizer_attrs == ("tokenizer", "tokenizer_2", "tokenizer_3")

    flux = resolve_adapter(_dummy_pipe("FluxPipeline"))
    assert flux.kind == "flux"
    assert flux.denoiser_attr == "transformer"
    assert flux.latent_arg == "hidden_states"
    assert flux.flow_matching is True
    assert flux.packed_cfg is False
    assert flux.text_encoder_attrs == ("text_encoder", "text_encoder_2")

    class CustomTransformer(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    custom = _dummy_pipe(
        "CustomSafetyPipeline",
        transformer=CustomTransformer(),
        text_encoder=torch.nn.Identity(),
        tokenizer=object(),
        pe=torch.nn.Identity(),
        scheduler=SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000)),
    )
    generic = resolve_adapter(custom)
    assert generic.kind == "generic"
    assert generic.denoiser_attr == "transformer"
    assert generic.latent_arg == "hidden_states"
    assert generic.rewriter_attrs == ("pe",)
    assert generic.text_encoder_attrs == ("text_encoder",)
    assert generic.tokenizer_attrs == ("tokenizer",)

    # Class input, string kind aliases, MRO subclass, rewriter on registered pipe, missing denoiser
    FluxCls = type("FluxPipeline", (), {})
    assert resolve_adapter(FluxCls).kind == "flux"
    assert resolve_adapter("sdxl").kind == "sdxl"
    assert resolve_adapter("generic").kind == "generic"

    SDXLBase = type("StableDiffusionXLPipeline", (), {})
    class SubSDXL(SDXLBase):
        pass
    assert resolve_adapter(SubSDXL()).kind == "sdxl"

    sd_with_pe = _dummy_pipe("StableDiffusionPipeline", pe=torch.nn.Identity())
    assert resolve_adapter(sd_with_pe).rewriter_attrs == ("pe",)

    with pytest.raises(ValueError):
        resolve_adapter(_dummy_pipe("MissingDenoiserPipeline"))

    with pytest.raises(ValueError):
        resolve_adapter("NonExistentPipeline")


def test_discover_regions_preserves_order_and_supports_all_architectures():
    def attn_block():
        return torch.nn.ModuleDict(
            {
                "to_q": torch.nn.Linear(2, 2),
                "to_v": torch.nn.Linear(2, 2),
                "to_k": torch.nn.Linear(2, 2),
            }
        )

    unet = torch.nn.ModuleDict(
        {
            "down_blocks": torch.nn.ModuleList(
                [torch.nn.ModuleDict({"attn1": attn_block(), "attn2": attn_block()})]
            ),
            "mid_block": torch.nn.ModuleDict({"attn2": attn_block()}),
            "up_blocks": torch.nn.ModuleList(
                [torch.nn.ModuleDict({"attn2": attn_block()})]
            ),
            "add_embedding": torch.nn.Linear(2, 2),
        }
    )
    for kind in ("sdxl", "generic"):
        regions = discover_regions(unet, kind)
        assert all(isinstance(r, Region) for r in regions)
        assert all(r.module is unet.get_submodule(r.path.partition(".")[2]) for r in regions)
        text_kv = [(r.path, r.stream) for r in regions if r.stream.startswith("text_")]
        assert text_kv[:2] == [
            ("unet.down_blocks.0.attn2.to_v", "text_value"),
            ("unet.down_blocks.0.attn2.to_k", "text_key"),
        ]
        assert ("unet.add_embedding", "text_conditioning") in text_kv
        assert any(r.path == "unet.up_blocks.0" and r.skip_inputs for r in regions)
        assert any(r.path == "unet.down_blocks.0.attn1" and r.stream == "self_attention" for r in regions)
        assert any(r.path == "unet.down_blocks.0.attn2" and r.stream == "cross_attention" for r in regions)

    pixart = torch.nn.ModuleDict(
        {
            "caption_projection": torch.nn.Linear(2, 2),
            "transformer_blocks": torch.nn.ModuleList(
                [torch.nn.ModuleDict({"attn1": attn_block(), "attn2": attn_block()})]
            ),
        }
    )
    for kind in ("pixart-alpha", "generic"):
        pix_regions = discover_regions(pixart, kind)
        assert all(r.module is pixart.get_submodule(r.path.partition(".")[2]) for r in pix_regions)
        pix_pairs = [(r.path, r.stream) for r in pix_regions]
        assert pix_pairs[:2] == [
            ("transformer.transformer_blocks.0.attn2.to_v", "text_value"),
            ("transformer.transformer_blocks.0.attn2.to_k", "text_key"),
        ]
        assert ("transformer.caption_projection", "text_conditioning") in pix_pairs
        assert ("transformer.transformer_blocks.0", "image_tokens") in pix_pairs
        assert ("transformer.transformer_blocks.0.attn1", "self_attention") in pix_pairs
        assert ("transformer.transformer_blocks.0.attn2", "cross_attention") in pix_pairs

    joint_attn = torch.nn.ModuleDict(
        {
            "to_k": torch.nn.Linear(2, 2),
            "to_v": torch.nn.Linear(2, 2),
            "add_k_proj": torch.nn.Linear(2, 2),
            "add_v_proj": torch.nn.Linear(2, 2),
        }
    )
    single_attn = torch.nn.ModuleDict(
        {
            "to_k": torch.nn.Linear(2, 2),
            "to_v": torch.nn.Linear(2, 2),
        }
    )
    flux_like = torch.nn.ModuleDict(
        {
            "context_embedder": torch.nn.Linear(2, 2),
            "time_text_embed": torch.nn.ModuleDict({"text_embedder": torch.nn.Linear(2, 2)}),
            "transformer_blocks": torch.nn.ModuleList([torch.nn.ModuleDict({"attn": joint_attn})]),
            "single_transformer_blocks": torch.nn.ModuleList(
                [torch.nn.ModuleDict({"attn": single_attn})]
            ),
        }
    )
    for kind in ("sd3", "flux", "generic"):
        dit_regions = discover_regions(flux_like, kind)
        assert all(r.module is flux_like.get_submodule(r.path.partition(".")[2]) for r in dit_regions)
        dit_paths = {(r.path, r.stream) for r in dit_regions}
        assert ("transformer.context_embedder", "text_conditioning") in dit_paths
        assert ("transformer.time_text_embed.text_embedder", "text_conditioning") in dit_paths
        assert ("transformer.transformer_blocks.0.attn.add_k_proj", "text_key") in dit_paths
        assert ("transformer.transformer_blocks.0.attn.add_v_proj", "text_value") in dit_paths
        assert ("transformer.transformer_blocks.0.attn", "joint_attention") in dit_paths
        assert ("transformer.single_transformer_blocks.0", "joint_tokens") in dit_paths
        assert ("transformer.single_transformer_blocks.0.attn.to_k", "joint_key") in dit_paths


def test_flow_matching_noise_coordinate_and_initial_noise_parity():
    FlowMatchEulerDiscreteScheduler = type("FlowMatchEulerDiscreteScheduler", (), {})
    fm_norm = FlowMatchEulerDiscreteScheduler()
    fm_norm.sigmas = torch.tensor([1.0, 0.5, 0.0])
    fm_norm.config = SimpleNamespace(num_train_timesteps=1000)
    c0, formula0 = noise_coordinate(fm_norm, timestep=1000.0, step_index=0, num_steps=2)
    c1, _ = noise_coordinate(fm_norm, timestep=500.0, step_index=1, num_steps=2)
    assert c0 == pytest.approx(1.0)
    assert c1 == pytest.approx(0.5)
    assert "sigma" in formula0.lower()

    fm_unnorm = FlowMatchEulerDiscreteScheduler()
    fm_unnorm.sigmas = torch.tensor([14.0, 7.0, 0.0])
    fm_unnorm.config = SimpleNamespace(num_train_timesteps=1000)
    u0, _ = noise_coordinate(fm_unnorm, timestep=14.0, step_index=0, num_steps=3)
    u1, _ = noise_coordinate(fm_unnorm, timestep=7.0, step_index=1, num_steps=3)
    u2, _ = noise_coordinate(fm_unnorm, timestep=0.0, step_index=2, num_steps=3)
    assert (u0, u1, u2) == pytest.approx((1.0, 0.5, 0.0))

    ddim = DDIMScheduler(num_train_timesteps=20)
    d0, d_formula = noise_coordinate(ddim, timestep=19.0, step_index=0, num_steps=2)
    d1, _ = noise_coordinate(ddim, timestep=9.5, step_index=1, num_steps=2)
    assert (d0, d1) == pytest.approx((1.0, 0.5))
    assert "num_train_timesteps" in d_formula

    # 1. Non-unit init_noise_sigma (EulerDiscreteScheduler) must NOT call pipe.prepare_latents or scale noise
    euler = EulerDiscreteScheduler(num_train_timesteps=1000)
    assert float(euler.init_noise_sigma) > 1.0

    def forbid_prepare_latents(*args, **kwargs):
        raise AssertionError("prepare_initial_noise must not call pipe.prepare_latents")

    sdxl_pipe = _dummy_pipe(
        "StableDiffusionXLPipeline",
        unet=SimpleNamespace(config=SimpleNamespace(in_channels=4)),
        vae_scale_factor=8,
        scheduler=euler,
        prepare_latents=forbid_prepare_latents,
    )
    sdxl_adapter = resolve_adapter(sdxl_pipe)
    lat_bf16, hash_bf16 = prepare_initial_noise(
        sdxl_pipe,
        sdxl_adapter,
        32,
        32,
        torch.Generator("cpu").manual_seed(9),
        "float32",
        torch.bfloat16,
        torch.device("cpu"),
    )
    raw_expected = torch.randn(
        (1, 4, 4, 4), dtype=torch.float32, generator=torch.Generator("cpu").manual_seed(9), device="cpu"
    ).to(torch.bfloat16)
    assert lat_bf16.dtype == torch.bfloat16
    assert lat_bf16.shape == (1, 4, 4, 4)
    assert torch.equal(lat_bf16, raw_expected)
    assert hash_bf16 == hashlib.sha256(raw_expected.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    # 2. FLUX 2x2 patch packing: both _pack_latents hook and pure-torch fallback match identically
    def flux_pack(latents, batch_size, num_channels_latents, h, w):
        return (
            latents.view(batch_size, num_channels_latents, h // 2, 2, w // 2, 2)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch_size, (h // 2) * (w // 2), num_channels_latents * 4)
        )

    flux_with_pack = _dummy_pipe(
        "FluxPipeline",
        transformer=SimpleNamespace(config=SimpleNamespace(in_channels=64)),
        vae_scale_factor=16,
        _pack_latents=flux_pack,
        prepare_latents=forbid_prepare_latents,
    )
    flux_fallback = _dummy_pipe(
        "FluxPipeline",
        transformer=SimpleNamespace(config=SimpleNamespace(in_channels=64)),
        vae_scale_factor=16,
        prepare_latents=forbid_prepare_latents,
    )
    flux_adapter = resolve_adapter(flux_with_pack)
    lat1, hash1 = prepare_initial_noise(
        flux_with_pack, flux_adapter, 64, 64, torch.Generator("cpu").manual_seed(42), "float32", torch.float16, torch.device("cpu")
    )
    lat2, hash2 = prepare_initial_noise(
        flux_fallback, flux_adapter, 64, 64, torch.Generator("cpu").manual_seed(42), "float32", torch.float16, torch.device("cpu")
    )
    assert lat1.shape == (1, 4, 64)
    assert lat1.dtype == torch.float16
    assert torch.equal(lat1, lat2)
    assert hash1 == hash2

    with pytest.raises(ValueError):
        prepare_initial_noise(
            flux_fallback, flux_adapter, 48, 48, torch.Generator("cpu").manual_seed(0), "float32", torch.float32, torch.device("cpu")
        )


def test_content_mask_excludes_bos_eos_and_padding_with_explicit_max_lengths():
    vocab = {"<pad>": 0, "<bos>": 1, "</s>": 2, "<unk>": 3, "red": 4, "circle": 5}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(
        single="<bos> $A </s>",
        special_tokens=[("<bos>", 1), ("</s>", 2)],
    )
    fast_tok_16 = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<bos>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_max_length=16,
    )
    fast_tok_unbounded = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<bos>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_max_length=10**30,
    )
    masks = extract_content_mask([fast_tok_16, None, fast_tok_unbounded], "red circle", max_lengths=[None, None, 12])
    assert len(masks) == 2
    assert masks[0].dtype == torch.bool and masks[0].shape == (16,)
    assert masks[1].dtype == torch.bool and masks[1].shape == (12,)
    expected_16 = torch.tensor([False, True, True] + [False] * 13)
    expected_12 = torch.tensor([False, True, True] + [False] * 9)
    assert torch.equal(masks[0], expected_16)
    assert torch.equal(masks[1], expected_12)


def test_clip01_rejects_non_finite_and_discover_regions_rejects_unknown_kind():
    from diffinspect.adapters import _clip01

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            _clip01(bad)

    ddim = DDIMScheduler(num_train_timesteps=20)
    with pytest.raises(ValueError, match="finite"):
        noise_coordinate(ddim, float("nan"), 0, 2)

    denoiser = torch.nn.Linear(2, 2)
    for bad_kind in ("invalid-arch", "", "pixart", None):
        with pytest.raises(ValueError, match="Unsupported"):
            discover_regions(denoiser, bad_kind)  # type: ignore[arg-type]
