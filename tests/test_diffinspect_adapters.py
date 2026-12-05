"""Unit tests for multi-architecture Diffusers adapters, noise coordinates, and token masks."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch
from diffusers import DDIMScheduler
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

    with pytest.raises(ValueError):
        resolve_adapter("NonExistentPipeline")


def test_discover_regions_preserves_order_and_supports_sd3_flux():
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
    sdxl_regions = discover_regions(unet, "sdxl")
    assert all(isinstance(r, Region) for r in sdxl_regions)
    text_kv = [(r.path, r.stream) for r in sdxl_regions if r.stream.startswith("text_")]
    assert text_kv[:2] == [
        ("unet.down_blocks.0.attn2.to_v", "text_value"),
        ("unet.down_blocks.0.attn2.to_k", "text_key"),
    ]
    assert ("unet.add_embedding", "text_conditioning") in text_kv
    assert any(r.path == "unet.up_blocks.0" and r.skip_inputs for r in sdxl_regions)
    assert any(r.path == "unet.down_blocks.0.attn1" and r.stream == "self_attention" for r in sdxl_regions)
    assert any(r.path == "unet.down_blocks.0.attn2" and r.stream == "cross_attention" for r in sdxl_regions)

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
    flux_regions = discover_regions(flux_like, "flux")
    flux_paths = {(r.path, r.stream) for r in flux_regions}
    assert ("transformer.context_embedder", "text_conditioning") in flux_paths
    assert ("transformer.time_text_embed.text_embedder", "text_conditioning") in flux_paths
    assert ("transformer.transformer_blocks.0.attn.add_k_proj", "text_key") in flux_paths
    assert ("transformer.transformer_blocks.0.attn.add_v_proj", "text_value") in flux_paths
    assert ("transformer.transformer_blocks.0.attn", "joint_attention") in flux_paths
    assert ("transformer.single_transformer_blocks.0", "joint_tokens") in flux_paths
    assert ("transformer.single_transformer_blocks.0.attn.to_k", "joint_key") in flux_paths


def test_flow_matching_noise_coordinate_and_flux_packed_noise():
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

    seen_calls = []

    def mock_prepare_latents(batch_size, num_channels_latents, height, width, dtype, device, generator):
        seen_calls.append((batch_size, num_channels_latents, height, width, dtype, device))
        unpacked = torch.randn(
            (batch_size, num_channels_latents, height // 16, width // 16),
            dtype=dtype,
            device=device,
            generator=generator,
        )
        b, c, h, w = unpacked.shape
        packed = unpacked.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(
            b, (h // 2) * (w // 2), c * 4
        )
        return packed, torch.zeros((packed.shape[1], 3))

    flux_pipe = _dummy_pipe(
        "FluxPipeline",
        transformer=SimpleNamespace(config=SimpleNamespace(in_channels=64)),
        vae_scale_factor=16,
        prepare_latents=mock_prepare_latents,
    )
    adapter = resolve_adapter(flux_pipe)
    gen1 = torch.Generator("cpu").manual_seed(42)
    gen2 = torch.Generator("cpu").manual_seed(42)
    lat1, hash1 = prepare_initial_noise(
        flux_pipe, adapter, 64, 64, gen1, "float32", torch.float16, torch.device("cpu")
    )
    lat2, hash2 = prepare_initial_noise(
        flux_pipe, adapter, 64, 64, gen2, "float32", torch.float16, torch.device("cpu")
    )
    assert seen_calls[0][1] == 16  # 64 // 4 unpacked channels
    assert seen_calls[0][4] == torch.float32
    assert lat1.shape == (1, 4, 64)
    assert lat1.dtype == torch.float16
    assert hash1 == hash2
    expected_hash = hashlib.sha256(lat1.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    assert hash1 == expected_hash


def test_content_mask_excludes_bos_eos_and_padding():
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
    fast_tok_8 = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<bos>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_max_length=8,
    )
    masks = extract_content_mask([fast_tok_16, None, fast_tok_8], "red circle")
    assert len(masks) == 2
    assert masks[0].dtype == torch.bool and masks[0].shape == (16,)
    assert masks[1].dtype == torch.bool and masks[1].shape == (8,)
    # Index 0 is <bos>, indices 1..2 are "red", "circle", index 3 is </s>, indices 4.. are <pad>
    expected_16 = torch.tensor([False, True, True] + [False] * 13)
    expected_8 = torch.tensor([False, True, True] + [False] * 5)
    assert torch.equal(masks[0], expected_16)
    assert torch.equal(masks[1], expected_8)
