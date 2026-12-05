"""End-to-end tests on locally initialized flow transformers, with no network or model downloads."""

import hashlib
from copy import deepcopy

import numpy as np
import pytest
import torch
from diffusers import (
    AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel,
    SD3Transformer2DModel, StableDiffusion3Pipeline,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, PreTrainedTokenizerFast,
    T5Config, T5EncoderModel,
)

from diffinspect.native import NativeBackend, load_native
from diffinspect.records import json_bytes


def tiny_flow(kind):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<pad>": 0, "</s>": 1, "<unk>": 2, "circle": 3}, unk_token="<unk>")),
        pad_token="<pad>", eos_token="</s>", unk_token="<unk>", model_max_length=8,
    )
    clip = CLIPTextConfig(vocab_size=4, hidden_size=8, projection_dim=8, intermediate_size=16,
                          num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=8,
                          pad_token_id=0, eos_token_id=1, bos_token_id=1)
    t5 = T5EncoderModel(T5Config(vocab_size=4, d_model=16, d_ff=32, num_layers=1,
                                 num_heads=2, d_kv=8, dropout_rate=0.0, pad_token_id=0))
    components = dict(
        tokenizer=tokenizer, tokenizer_2=deepcopy(tokenizer),
        scheduler=FlowMatchEulerDiscreteScheduler(shift=1.5),
        vae=AutoencoderKL(block_out_channels=(8,), layers_per_block=1, norm_num_groups=4,
                          down_block_types=("DownEncoderBlock2D",), up_block_types=("UpDecoderBlock2D",),
                          latent_channels=4, shift_factor=0.0),
    )
    if kind == "sd3":
        transformer = SD3Transformer2DModel(
            sample_size=8, patch_size=2, in_channels=4, out_channels=4, num_layers=2,
            num_attention_heads=2, attention_head_dim=8, joint_attention_dim=16,
            caption_projection_dim=16, pooled_projection_dim=16, pos_embed_max_size=8,
            dual_attention_layers=(0,),
        )
        return StableDiffusion3Pipeline(
            transformer=transformer, text_encoder=CLIPTextModelWithProjection(clip),
            text_encoder_2=CLIPTextModelWithProjection(clip), tokenizer_3=deepcopy(tokenizer),
            text_encoder_3=t5, **components,
        )
    transformer = FluxTransformer2DModel(
        in_channels=16, num_layers=1, num_single_layers=1, attention_head_dim=8,
        num_attention_heads=2, joint_attention_dim=16, pooled_projection_dim=8,
        guidance_embeds=True, axes_dims_rope=(2, 2, 4),
    )
    return FluxPipeline(transformer=transformer, text_encoder=CLIPTextModel(clip), text_encoder_2=t5, **components)


@pytest.mark.parametrize("kind", ["sd3", "flux"])
def test_local_flow_pipeline_matches_native_random_latents_and_observes_joint_streams(kind, tmp_path):
    torch.set_num_threads(1)
    pipe = tiny_flow(kind)
    pipe.set_progress_bar_config(disable=True)
    pipe.save_pretrained(tmp_path)
    backend = load_native(tmp_path, local_only=True)
    assert backend.kind == kind
    settings = dict(steps=2, width=8, height=8, guidance_scale=3.0)
    native = backend.run("circle", 11, settings, {}, capture=False)
    assert native["image"] is not None, native["events"]
    with torch.inference_mode():
        direct = backend.pipe(prompt="circle", width=8, height=8, num_inference_steps=2,
                              guidance_scale=3.0, generator=torch.Generator("cpu").manual_seed(11),
                              output_type="np").images[0]
    assert hashlib.sha256(np.ascontiguousarray(direct).tobytes()).hexdigest() == native["raw_image_hash"]
    for all_layers in (False, True):
        run = backend.run("circle", 11, settings, {"all_layers": all_layers}, capture=True)
        assert run["raw_image_hash"] == native["raw_image_hash"], run["events"]
        assert native["noise_hash"] == run["noise_hash"]
        stages = {s["path"]: s for s in run["stages"]}
        for suffix in (("", "_2", "_3") if kind == "sd3" else ("", "_2")):
            assert stages["tokenizer" + suffix]["executed"] and stages["text_encoder" + suffix]["executed"]
        expected = {(float(t), float(s)) for t, s in zip(backend.pipe.scheduler.timesteps, backend.pipe.scheduler.sigmas)}
        assert {(r["timestep"], r["sigma"]) for r in stages["scheduler.sigmas"]["readings"]} == expected
        regions = run["regions"]
        collected_sigmas = {r["noise_level"] for r in regions if r["stream"] == "model_prediction"}
        assert collected_sigmas == {s for _, s in expected}
        streams = {r["stream"] for r in regions}
        assert {"text_tokens", "image_tokens", "text_key", "image_key", "model_prediction"} <= streams
        paired = [r for r in regions if r["stream"] in {"model_prediction", "image_tokens", "text_tokens"}]
        if kind == "sd3":
            assert all("cfg_delta" in r for r in paired)
            assert any(r["stream"] == "image_key" and ".attn2." in r["module"] for r in regions)
            assert not any(r["stream"] == "text_tokens" and r["module"].endswith("blocks.1") for r in regions)
        else:
            assert not any("cfg_delta" in r for r in regions)
            assert {"text_tokens", "image_tokens"} <= {r["stream"] for r in regions if "single_transformer_blocks.0" in r["module"]}
        assert json_bytes([run["regions"], run["stages"]])
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules())


def test_sd3_optional_t5_absence_and_flow_dimension_validation():
    torch.set_num_threads(1)
    pipe = tiny_flow("sd3")
    pipe.text_encoder_3 = pipe.tokenizer_3 = None
    backend = NativeBackend(pipe, "sd3", {}, "cpu", torch.float32)
    result = backend.run("circle", 9, dict(steps=1, height=8, width=8, guidance_scale=1.), {}, capture=True)
    assert result["image"] is not None, result["events"]
    stages = {s["path"]: s for s in result["stages"]}
    assert stages["text_encoder_3"]["observability"] == stages["tokenizer_3"]["observability"] == "absent"
    with pytest.raises(ValueError, match="multiple"):
        backend.run("circle", 9, dict(steps=1, height=7, width=8, guidance_scale=1.), {}, capture=True)
