"""Multi-architecture Diffusers pipeline adapter registry, region discovery, and noise/token helpers."""

from __future__ import annotations

import hashlib
import inspect
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class Region:
    """Named denoiser submodule hook target and semantic stream."""

    path: str
    block: str
    stream: str
    module: nn.Module
    skip_inputs: bool = False


@dataclass(frozen=True)
class PipelineAdapter:
    """Architecture metadata and component attribute contract for a Diffusers pipeline."""

    kind: str
    denoiser_attr: str
    latent_arg: str
    guidance_arg: str
    packed_cfg: bool
    flow_matching: bool
    text_encoder_attrs: tuple[str, ...]
    tokenizer_attrs: tuple[str, ...]
    rewriter_attrs: tuple[str, ...] = ()


_ADAPTERS: dict[str, PipelineAdapter] = {
    "StableDiffusionPipeline": PipelineAdapter(
        kind="unet",
        denoiser_attr="unet",
        latent_arg="sample",
        guidance_arg="guidance_scale",
        packed_cfg=True,
        flow_matching=False,
        text_encoder_attrs=("text_encoder",),
        tokenizer_attrs=("tokenizer",),
    ),
    "StableDiffusionXLPipeline": PipelineAdapter(
        kind="sdxl",
        denoiser_attr="unet",
        latent_arg="sample",
        guidance_arg="guidance_scale",
        packed_cfg=True,
        flow_matching=False,
        text_encoder_attrs=("text_encoder", "text_encoder_2"),
        tokenizer_attrs=("tokenizer", "tokenizer_2"),
    ),
    "PixArtAlphaPipeline": PipelineAdapter(
        kind="pixart-alpha",
        denoiser_attr="transformer",
        latent_arg="hidden_states",
        guidance_arg="guidance_scale",
        packed_cfg=True,
        flow_matching=False,
        text_encoder_attrs=("text_encoder",),
        tokenizer_attrs=("tokenizer",),
    ),
    "StableDiffusion3Pipeline": PipelineAdapter(
        kind="sd3",
        denoiser_attr="transformer",
        latent_arg="hidden_states",
        guidance_arg="guidance_scale",
        packed_cfg=True,
        flow_matching=True,
        text_encoder_attrs=("text_encoder", "text_encoder_2", "text_encoder_3"),
        tokenizer_attrs=("tokenizer", "tokenizer_2", "tokenizer_3"),
    ),
    "FluxPipeline": PipelineAdapter(
        kind="flux",
        denoiser_attr="transformer",
        latent_arg="hidden_states",
        guidance_arg="guidance_scale",
        packed_cfg=False,
        flow_matching=True,
        text_encoder_attrs=("text_encoder", "text_encoder_2"),
        tokenizer_attrs=("tokenizer", "tokenizer_2"),
    ),
}
_ADAPTERS_BY_KIND: dict[str, PipelineAdapter] = {
    adapter.kind: adapter for adapter in _ADAPTERS.values()
}
_SUPPORTED_KINDS: frozenset[str] = frozenset(_ADAPTERS_BY_KIND) | {"generic"}
_TEXT_ENCODER_SLOTS = ("text_encoder", "text_encoder_2", "text_encoder_3")
_TOKENIZER_SLOTS = ("tokenizer", "tokenizer_2", "tokenizer_3")
_REWRITER_SLOTS = ("pe", "prompt_enhancer")


def _is_flow_matching(scheduler: Any) -> bool:
    if scheduler is None:
        return False
    if "FlowMatch" in type(scheduler).__name__:
        return True
    config = getattr(scheduler, "config", None)
    return (
        getattr(config, "prediction_type", None) == "flow_matching"
        or bool(getattr(config, "use_flow_sigmas", False))
    )


def _call_param_names(target: Any) -> set[str]:
    if not callable(target):
        return set()
    try:
        return set(inspect.signature(target).parameters)
    except (TypeError, ValueError):
        return set()


def _present_attrs(pipe: Any, candidates: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(attr for attr in candidates if getattr(pipe, attr, None) is not None)


def _generic_adapter(pipe: Any) -> PipelineAdapter:
    if getattr(pipe, "unet", None) is not None:
        denoiser_attr = "unet"
    elif getattr(pipe, "transformer", None) is not None:
        denoiser_attr = "transformer"
    else:
        raise ValueError(
            f"Unsupported pipeline {type(pipe).__name__!r}: expected 'unet' or 'transformer' attribute"
        )
    denoiser = getattr(pipe, denoiser_attr)
    forward_params = _call_param_names(getattr(denoiser, "forward", None))
    if "sample" in forward_params:
        latent_arg = "sample"
    elif "hidden_states" in forward_params:
        latent_arg = "hidden_states"
    else:
        latent_arg = "sample" if denoiser_attr == "unet" else "hidden_states"

    call_params = _call_param_names(pipe)
    if "guidance_scale" in call_params or "true_cfg_scale" not in call_params:
        guidance_arg = "guidance_scale"
    else:
        guidance_arg = "true_cfg_scale"

    return PipelineAdapter(
        kind="generic",
        denoiser_attr=denoiser_attr,
        latent_arg=latent_arg,
        guidance_arg=guidance_arg,
        packed_cfg="true_cfg_scale" not in call_params,
        flow_matching=_is_flow_matching(getattr(pipe, "scheduler", None)),
        text_encoder_attrs=_present_attrs(pipe, _TEXT_ENCODER_SLOTS),
        tokenizer_attrs=_present_attrs(pipe, _TOKENIZER_SLOTS),
        rewriter_attrs=_present_attrs(pipe, _REWRITER_SLOTS),
    )


def resolve_adapter(pipe_or_name: Any) -> PipelineAdapter:
    """Resolve a PipelineAdapter from a Diffusers pipeline instance, class, class name, or kind."""
    if isinstance(pipe_or_name, str):
        if pipe_or_name in _ADAPTERS:
            return _ADAPTERS[pipe_or_name]
        if pipe_or_name in _ADAPTERS_BY_KIND:
            return _ADAPTERS_BY_KIND[pipe_or_name]
        if pipe_or_name == "generic":
            return PipelineAdapter(
                kind="generic",
                denoiser_attr="transformer",
                latent_arg="hidden_states",
                guidance_arg="guidance_scale",
                packed_cfg=True,
                flow_matching=False,
                text_encoder_attrs=("text_encoder",),
                tokenizer_attrs=("tokenizer",),
            )
        raise ValueError(f"Unsupported pipeline or adapter kind {pipe_or_name!r}")

    cls = pipe_or_name if isinstance(pipe_or_name, type) else type(pipe_or_name)
    for base in cls.__mro__:
        adapter = _ADAPTERS.get(base.__name__)
        if adapter is not None:
            if isinstance(pipe_or_name, type):
                return adapter
            rewriters = _present_attrs(pipe_or_name, _REWRITER_SLOTS)
            return replace(adapter, rewriter_attrs=rewriters) if rewriters else adapter

    if isinstance(pipe_or_name, type):
        raise ValueError(f"Unsupported pipeline class {pipe_or_name.__name__!r}")
    return _generic_adapter(pipe_or_name)


def _infer_generic_kind(denoiser: nn.Module) -> str:
    if any(hasattr(denoiser, attr) for attr in ("down_blocks", "up_blocks", "mid_block")):
        return "unet"
    for name, _ in denoiser.named_modules():
        if name.startswith("single_transformer_blocks") or name == "context_embedder":
            return "flux"
    return "pixart-alpha"


def _projection_regions(denoiser: nn.Module, kind: str, root: str) -> list[Region]:
    """Discover weighted attention K/V projections in the denoiser's module-registration order."""
    regions: list[Region] = []
    for name, module in denoiser.named_modules():
        if not isinstance(getattr(module, "weight", None), torch.Tensor):
            continue
        parts = name.split(".")
        leaf = parts[-1]
        lower = name.lower()
        block = parts[0] if parts[0] == "mid_block" else ".".join(parts[:2])

        if kind in {"unet", "sdxl"}:
            if "attn1" not in lower and ("to_k" in lower or "to_v" in lower) and (
                "attn2" in lower or "cross" in lower
            ):
                stream = "text_key" if leaf == "to_k" else "text_value"
                regions.append(Region(f"{root}.{name}", block, stream, module))
        elif kind == "pixart-alpha":
            if (
                "attn1" not in lower
                and ("to_k" in lower or "to_v" in lower)
                and "transformer_blocks" in lower
                and "attn2" in lower
            ):
                stream = "text_key" if leaf == "to_k" else "text_value"
                regions.append(Region(f"{root}.{name}", block, stream, module))
        elif kind in {"sd3", "flux"} and len(parts) >= 3 and parts[-2] == "attn":
            if leaf in {"add_k_proj", "add_v_proj"}:
                stream = "text_key" if leaf == "add_k_proj" else "text_value"
                regions.append(Region(f"{root}.{name}", block, stream, module))
            elif leaf in {"to_k", "to_v"}:
                prefix = "joint" if parts[0] == "single_transformer_blocks" else "image"
                stream = f"{prefix}_{'key' if leaf == 'to_k' else 'value'}"
                regions.append(Region(f"{root}.{name}", block, stream, module))
    return regions


def discover_regions(denoiser: nn.Module, kind: str) -> list[Region]:
    """Discover hookable architectural regions and semantic streams for a denoiser."""
    normalized = kind.strip().lower() if isinstance(kind, str) else kind
    if normalized not in _SUPPORTED_KINDS:
        raise ValueError(
            f"Unsupported denoiser kind {kind!r}; expected one of {sorted(_SUPPORTED_KINDS)}"
        )
    effective = _infer_generic_kind(denoiser) if normalized == "generic" else normalized
    root = "unet" if effective in {"unet", "sdxl"} else "transformer"
    regions = _projection_regions(denoiser, effective, root)

    for name, module in denoiser.named_modules():
        parts = name.split(".")
        path = f"{root}.{name}"
        if effective in {"unet", "sdxl"}:
            is_block = len(parts) == 2 and parts[0] in {"up_blocks", "down_blocks"}
            if is_block or name == "mid_block":
                regions.append(Region(path, name, "spatial", module))
                if parts[0] == "up_blocks":
                    regions.append(Region(path, name, "skip_input", module, skip_inputs=True))
            elif name in {"encoder_hid_proj", "add_embedding"}:
                regions.append(Region(path, name, "text_conditioning", module))
            elif parts[-1] in {"attn1", "attn2"}:
                block = parts[0] if parts[0] == "mid_block" else ".".join(parts[:2])
                stream = "self_attention" if parts[-1] == "attn1" else "cross_attention"
                regions.append(Region(path, block, stream, module))
        elif effective == "pixart-alpha":
            if len(parts) == 2 and parts[0] == "transformer_blocks":
                regions.append(Region(path, name, "image_tokens", module))
            elif name == "caption_projection":
                regions.append(Region(path, name, "text_conditioning", module))
            elif parts[-1] in {"attn1", "attn2"}:
                block = ".".join(parts[:2]) if len(parts) >= 2 else name
                stream = "self_attention" if parts[-1] == "attn1" else "cross_attention"
                regions.append(Region(path, block, stream, module))
        else:
            if len(parts) == 2 and parts[0] == "transformer_blocks":
                regions.append(Region(path, name, "image_tokens", module))
            elif len(parts) == 2 and parts[0] == "single_transformer_blocks":
                regions.append(Region(path, name, "joint_tokens", module))
            elif name in {"context_embedder", "time_text_embed.text_embedder"}:
                regions.append(Region(path, name, "text_conditioning", module))
            elif parts[-1] == "attn" and parts[0] in {
                "transformer_blocks",
                "single_transformer_blocks",
            }:
                regions.append(Region(path, ".".join(parts[:2]), "joint_attention", module))
    return regions


def _clip01(value: float) -> float:
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Expected finite noise coordinate value, got {value!r}")
    return max(0.0, min(1.0, x))


def _extract_sigmas(scheduler: Any) -> list[float] | None:
    sigmas = getattr(scheduler, "sigmas", None)
    if sigmas is None:
        return None
    if isinstance(sigmas, torch.Tensor):
        vals = sigmas.detach().cpu().reshape(-1).tolist()
    else:
        vals = [float(v) for v in sigmas]
    if not vals or not all(math.isfinite(v) for v in vals):
        return None
    return vals


def _normalized_sigma(scheduler: Any, step_index: int) -> float | None:
    vals = _extract_sigmas(scheduler)
    if (
        vals is not None
        and min(vals) >= -1e-6
        and max(vals) <= 1.0 + 1e-6
        and 0 <= step_index < len(vals)
    ):
        return _clip01(vals[step_index])
    return None


def noise_coordinate(
    scheduler: Any,
    timestep: float,
    step_index: int,
    num_steps: int,
) -> tuple[float, str]:
    """Map the current denoising step to a normalized noise coordinate in [0, 1]."""
    linear_formula = "1 - step_index / max(1, num_steps - 1), clipped to [0,1]"
    flow_formula = "flow-matching scheduler sigma clipped to [0,1]"
    discrete_formula = "scheduler timestep / (num_train_timesteps - 1), clipped to [0,1]"

    if _is_flow_matching(scheduler):
        sigma = _normalized_sigma(scheduler, step_index)
        if sigma is not None:
            return sigma, flow_formula
        return _clip01(1.0 - float(step_index) / max(1, num_steps - 1)), linear_formula

    train_steps = getattr(getattr(scheduler, "config", None), "num_train_timesteps", None)
    if train_steps is not None:
        return _clip01(float(timestep) / max(1, int(train_steps) - 1)), discrete_formula

    sigma = _normalized_sigma(scheduler, step_index)
    if sigma is not None:
        return sigma, flow_formula
    return _clip01(1.0 - float(step_index) / max(1, num_steps - 1)), linear_formula


def prepare_initial_noise(
    pipe: Any,
    adapter: PipelineAdapter,
    height: int,
    width: int,
    generator: torch.Generator,
    noise_dtype: str,
    precision: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, str]:
    """Sample unscaled deterministic initial latents on CPU and return (latents_on_device, sha256)."""
    sample_dtype = torch.float32 if noise_dtype == "float32" else precision
    denoiser = getattr(pipe, adapter.denoiser_attr)
    in_channels = getattr(getattr(denoiser, "config", None), "in_channels", 4)
    scale = getattr(pipe, "vae_scale_factor", 8)
    if height <= 0 or width <= 0 or height % scale or width % scale:
        raise ValueError(
            f"Height and width must be positive multiples of the VAE scale {scale}"
        )
    latent_h, latent_w = height // scale, width // scale
    num_channels = max(1, in_channels // 4) if adapter.kind == "flux" else in_channels
    if adapter.kind == "flux" and (latent_h % 2 or latent_w % 2):
        raise ValueError(
            f"FLUX latent dimensions ({latent_h}x{latent_w}) must be even for 2x2 patch packing"
        )

    latents = torch.randn(
        (1, num_channels, latent_h, latent_w),
        dtype=sample_dtype,
        generator=generator,
        device="cpu",
    )
    if adapter.kind == "flux":
        pack = getattr(pipe, "_pack_latents", None)
        if callable(pack):
            latents = pack(latents, 1, num_channels, latent_h, latent_w)
        else:
            latents = (
                latents.view(1, num_channels, latent_h // 2, 2, latent_w // 2, 2)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(1, (latent_h // 2) * (latent_w // 2), num_channels * 4)
            )

    cpu_latents = latents.detach().to(device="cpu", dtype=precision).contiguous()
    noise_hash = hashlib.sha256(cpu_latents.view(torch.uint8).numpy().tobytes()).hexdigest()
    return cpu_latents.to(device=device), noise_hash


def extract_content_mask(
    tokenizers: Sequence[Any],
    prompt: str,
    max_lengths: Sequence[int | None] | None = None,
) -> list[torch.Tensor]:
    """Build one 1D boolean content mask per tokenizer, excluding BOS/EOS/CLS/SEP/PAD tokens."""
    if max_lengths is not None and len(max_lengths) != len(tokenizers):
        raise ValueError(
            f"max_lengths length ({len(max_lengths)}) must match tokenizers length ({len(tokenizers)})"
        )
    lengths = max_lengths if max_lengths is not None else [None] * len(tokenizers)
    masks: list[torch.Tensor] = []
    for tok, explicit_len in zip(tokenizers, lengths):
        if tok is None:
            continue
        max_length = (
            explicit_len if explicit_len is not None else getattr(tok, "model_max_length", None)
        )
        call_kwargs: dict[str, Any] = {"truncation": True, "return_tensors": "pt"}
        if isinstance(max_length, int) and (
            (explicit_len is not None and max_length > 0) or 0 < max_length <= 4096
        ):
            call_kwargs.update(padding="max_length", max_length=max_length)
        else:
            call_kwargs["padding"] = True

        try:
            encoded = tok(prompt, return_special_tokens_mask=True, **call_kwargs)
        except TypeError:
            encoded = tok(prompt, **call_kwargs)

        input_ids = torch.as_tensor(encoded["input_ids"]).detach().cpu().reshape(-1)
        mask = torch.ones(input_ids.shape, dtype=torch.bool)

        attention_mask = encoded.get("attention_mask") if hasattr(encoded, "get") else None
        if attention_mask is not None:
            mask &= torch.as_tensor(attention_mask).detach().cpu().reshape(-1).bool()

        special_mask = encoded.get("special_tokens_mask") if hasattr(encoded, "get") else None
        if special_mask is not None:
            mask &= ~torch.as_tensor(special_mask).detach().cpu().reshape(-1).bool()

        for attr in ("bos_token_id", "eos_token_id", "cls_token_id", "sep_token_id", "pad_token_id"):
            tid = getattr(tok, attr, None)
            if tid is not None:
                mask &= input_ids != tid

        masks.append(mask.cpu())
    return masks
