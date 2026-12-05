"""Declared Diffusers pipeline contracts used by observation and inventory."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Protocol, runtime_checkable

import torch


@dataclass(frozen=True)
class Region:
    path: str
    block: str
    stream: str
    module: torch.nn.Module
    skip_inputs: bool = False
    output_index: int | None = None


@dataclass(frozen=True)
class CausalNomination:
    """Installed replay contract. Only the declared nomination fields enter trace JSON."""

    module_prefix: str
    require_cfg_conditioned: bool
    require_case_capture: bool

    def coordinate(self, backend, settings, args, kwargs, index):
        """Return the model timestep, noise level and whether a packed CFG pair was observed."""
        raise ValueError("The adapter has no installed replay coordinate contract.")

    def output_slice(self, path, module, args, kwargs, value, paired, semantic):
        """Return the verified batch slice, or None when using the whole output."""
        if not self.require_cfg_conditioned:
            return None
        from .layers import _has_batch_contract

        if (not paired or value.ndim < 2 or value.shape[0] != 2
                or not (semantic or _has_batch_contract(path, module, args, kwargs))):
            raise ValueError("Candidate lacks a verified conditioned CFG branch on replay.")
        return slice(1, 2)


class _FixtureReplay(CausalNomination):
    def coordinate(self, backend, settings, args, kwargs, index):
        return index, float(args[2]), False


class _UNetReplay(CausalNomination):
    def coordinate(self, backend, settings, args, kwargs, index):
        timestep = kwargs["timestep"] if "timestep" in kwargs else args[1]
        sample = kwargs.get("sample", args[0] if args else None)
        text = kwargs.get("encoder_hidden_states", args[2] if len(args) > 2 else None)
        time = float(torch.as_tensor(timestep).reshape(-1)[0].item())
        time, level, _ = backend.adapter.step(backend.pipe.scheduler, time, index)
        paired = (
            settings["guidance_scale"] > 1
            and getattr(backend.denoiser.config, "time_cond_proj_dim", None) is None
            and isinstance(sample, torch.Tensor) and sample.ndim == 4 and sample.shape[0] == 2
            and isinstance(text, torch.Tensor) and text.ndim == 3 and text.shape[0] == 2
        )
        return time, level, paired


FIXTURE_NOMINATION = _FixtureReplay("denoiser.", require_cfg_conditioned=False, require_case_capture=False)


def _flow_regions(denoiser):
    """Named returns and projections in the standard SD3 and FLUX transformer contracts."""
    regions = []
    for name, module in denoiser.named_modules():
        parts = name.split(".")
        path = f"transformer.{name}"
        if name in {"context_embedder", "time_text_embed.text_embedder", "time_text_embed.guidance_embedder"}:
            stream = {"context_embedder": "text_conditioning", "time_text_embed.text_embedder": "pooled_text",
                      "time_text_embed.guidance_embedder": "guidance_embedding"}[name]
            regions.append(Region(path, name, stream, module))
        if parts[0] not in {"transformer_blocks", "single_transformer_blocks"}:
            continue
        block = ".".join(parts[:2])
        if len(parts) == 2:
            if not getattr(module, "context_pre_only", False):
                regions.append(Region(path, block, "text_tokens", module, output_index=0))
            regions.append(Region(path, block, "image_tokens", module, output_index=1))
        elif len(parts) == 4 and parts[2] in {"attn", "attn2"}:
            name_parts = parts[3]
            if name_parts in {"to_q", "to_k", "to_v"}:
                prefix = "joint" if parts[0] == "single_transformer_blocks" else "image"
                feature = {"to_q": "query", "to_k": "key", "to_v": "value"}[name_parts]
            elif parts[2] == "attn" and name_parts in {"add_q_proj", "add_k_proj", "add_v_proj"}:
                prefix = "text"
                feature = {"add_q_proj": "query", "add_k_proj": "key", "add_v_proj": "value"}[name_parts]
            else:
                continue
            regions.append(Region(path, block, f"{prefix}_{feature}", module))
    return regions


def _text_projections(denoiser, root):
    """Yield weighted cross-attention K/V paths in the model's registration order."""
    for name, module in denoiser.named_modules():
        lower = name.lower()
        if "attn1" in lower or not ("to_k" in lower or "to_v" in lower):
            continue
        if root == "unet":
            cross_attention = "attn2" in lower or "cross" in lower
        else:
            cross_attention = "transformer_blocks" in lower and "attn2" in lower
        if cross_attention and isinstance(getattr(module, "weight", None), torch.Tensor):
            yield name, module


def _cross_attention_regions(denoiser, root):
    for name, module in _text_projections(denoiser, root):
        parts = name.split(".")
        block = parts[0] if parts[0] == "mid_block" else ".".join(parts[:2])
        stream = "text_key" if parts[-1] == "to_k" else "text_value"
        yield Region(f"{root}.{name}", block, stream, module)


@runtime_checkable
class Adapter(Protocol):
    kind: str
    pipeline: str
    root: str
    encoder_suffixes: tuple[str, ...]
    packed_cfg: bool
    flow: bool
    noise_coordinate: str

    def discover(self, denoiser): ...
    def capabilities(self): ...
    def inventory(self, pipe, specs): ...
    def step(self, scheduler, timestep, call_index): ...
    def output_field(self, output, name): ...


class _Base:
    causal_nomination = None
    packed_cfg = True
    flow = False
    encoder_suffixes = ("",)
    noise_coordinate = "scheduler timestep / (num_train_timesteps - 1), clipped to [0,1]"

    def capabilities(self):
        return {
            "contract_version": 1, "pipeline": self.pipeline, "backend": self.kind,
            "denoiser_path": self.root, "encoder_suffixes": list(self.encoder_suffixes),
            "packed_cfg": self.packed_cfg, "noise_coordinate": self.noise_coordinate,
            "streams": list(self.streams), "attention_probabilities": "processor-dependent",
            "checker_receipts": ["checker_forward", "pipeline_output"],
            "causal_nomination": asdict(self.causal_nomination) if self.causal_nomination else None,
        }

    def inventory(self, pipe, specs):
        from .capture import component_inventory
        return component_inventory(pipe, self, specs)

    def step(self, scheduler, timestep, call_index):
        steps = scheduler.config.num_train_timesteps
        return timestep, max(0.0, min(1.0, timestep / max(1, steps - 1))), None

    def output_field(self, output, name):
        return output.get(name) if isinstance(output, Mapping) else getattr(output, name, None)


class UNetAdapter(_Base):
    kind, pipeline, root = "unet", "StableDiffusionPipeline", "unet"
    causal_nomination = _UNetReplay("unet.", require_cfg_conditioned=True, require_case_capture=True)
    streams = ("spatial", "skip_input", "text_key", "text_value", "text_conditioning", "model_prediction")

    def discover(self, denoiser):
        regions = list(_cross_attention_regions(denoiser, self.root))
        for name, module in denoiser.named_modules():
            parts = name.split(".")
            path = f"{self.root}.{name}"
            if name == "mid_block" or len(parts) == 2 and parts[0] in {"up_blocks", "down_blocks"}:
                regions.append(Region(path, name, "spatial", module))
                if parts[0] == "up_blocks":
                    regions.append(Region(path, name, "skip_input", module, skip_inputs=True))
            elif name == "encoder_hid_proj":
                regions.append(Region(path, name, "text_conditioning", module))
        return regions


class PixArtAdapter(_Base):
    kind, pipeline, root = "pixart-alpha", "PixArtAlphaPipeline", "transformer"
    streams = ("image_tokens", "text_conditioning", "text_key", "text_value", "model_prediction")

    def discover(self, denoiser):
        regions = list(_cross_attention_regions(denoiser, self.root))
        for name, module in denoiser.named_modules():
            parts = name.split(".")
            if len(parts) == 2 and parts[0] == "transformer_blocks":
                regions.append(Region(f"{self.root}.{name}", name, "image_tokens", module))
            elif name == "caption_projection":
                regions.append(Region(f"{self.root}.{name}", name, "text_conditioning", module))
        return regions


class _FlowAdapter(_Base):
    root = "transformer"
    flow = True
    noise_coordinate = "scheduler.sigmas at the active scheduler step index"
    streams = ("text_conditioning", "pooled_text", "text_tokens", "image_tokens",
               "image_query", "image_key", "image_value", "text_query", "text_key",
               "text_value", "model_prediction")

    def discover(self, denoiser):
        return _flow_regions(denoiser)

    def step(self, scheduler, timestep, call_index):
        index = getattr(scheduler, "step_index", None)
        if index is None:
            index = getattr(scheduler, "begin_index", None)
        if index is None:
            index = call_index
        sigmas, timesteps = getattr(scheduler, "sigmas", None), getattr(scheduler, "timesteps", ())
        if sigmas is None or not 0 <= index < min(len(sigmas), len(timesteps)):
            return timestep, None, None
        sigma, time = float(sigmas[index]), float(timesteps[index])
        noise = sigma if math.isfinite(sigma) and 0 <= sigma <= 1 else None
        reading = {"step_index": int(index), "timestep": time, "sigma": noise, "model_timestep": timestep}
        return time, noise, reading


class SD3Adapter(_FlowAdapter):
    kind, pipeline = "sd3", "StableDiffusion3Pipeline"
    encoder_suffixes = ("", "_2", "_3")


class FluxAdapter(_FlowAdapter):
    kind, pipeline = "flux", "FluxPipeline"
    packed_cfg = False
    encoder_suffixes = ("", "_2")
    streams = _FlowAdapter.streams + ("guidance_embedding", "joint_query", "joint_key", "joint_value")


ADAPTERS = {a.kind: a for a in (UNetAdapter(), PixArtAdapter(), SD3Adapter(), FluxAdapter())}
PIPELINES = {a.pipeline: a for a in ADAPTERS.values()}


def causal_nomination(model) -> CausalNomination | None:
    """Older traces inherit the installed contract. A trace can never extend it."""
    kind = model.get("backend")
    installed = FIXTURE_NOMINATION if kind == "fixture" else getattr(ADAPTERS.get(kind), "causal_nomination", None)
    recorded = model.get("adapter", {})
    if installed is None or not isinstance(recorded, Mapping) or recorded.get("backend", kind) != kind:
        return None
    if "causal_nomination" in recorded and recorded["causal_nomination"] != asdict(installed):
        return None
    return installed


def get_adapter(kind):
    if isinstance(kind, str):
        if kind not in ADAPTERS:
            raise ValueError(f"Unsupported diffusion backend {kind!r}")
        return ADAPTERS[kind]
    if not isinstance(kind, Adapter):
        raise ValueError("A diffusion adapter must implement the instrumentation contract")
    return kind
