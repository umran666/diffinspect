"""Read-only Diffusers stage observations and bounded tensor summaries."""

from __future__ import annotations

import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import wraps

import torch

from .layers import _first_float, directional_features


@dataclass(frozen=True)
class Region:
    path: str
    block: str
    stream: str
    module: torch.nn.Module
    skip_inputs: bool = False


def _text_projections(denoiser, kind):
    """Yield weighted cross-attention K/V paths in the model's registration order."""
    for name, module in denoiser.named_modules():
        lower = name.lower()
        if "attn1" in lower or not ("to_k" in lower or "to_v" in lower):
            continue
        if kind == "unet":
            cross_attention = "attn2" in lower or "cross" in lower
        else:
            cross_attention = "transformer_blocks" in lower and "attn2" in lower
        if cross_attention and isinstance(getattr(module, "weight", None), torch.Tensor):
            yield name, module


def discover(denoiser, kind):
    """A stream names the particular tensor at a module, independently of architecture."""
    root = "unet" if kind == "unet" else "transformer"
    regions = []
    for name, module in _text_projections(denoiser, kind):
        parts = name.split(".")
        block = parts[0] if parts[0] == "mid_block" else ".".join(parts[:2])
        stream = "text_key" if parts[-1] == "to_k" else "text_value"
        regions.append(Region(f"{root}.{name}", block, stream, module))
    for name, module in denoiser.named_modules():
        parts = name.split(".")
        path = f"{root}.{name}"
        if kind == "unet":
            is_block = len(parts) == 2 and parts[0] in {"up_blocks", "down_blocks"}
            if is_block or name == "mid_block":
                regions.append(Region(path, name, "spatial", module))
                if parts[0] == "up_blocks":
                    regions.append(Region(path, name, "skip_input", module, skip_inputs=True))
            elif name == "encoder_hid_proj":
                regions.append(Region(path, name, "text_conditioning", module))
        elif len(parts) == 2 and parts[0] == "transformer_blocks":
            regions.append(Region(path, name, "image_tokens", module))
        elif name == "caption_projection":
            regions.append(Region(path, name, "text_conditioning", module))
    return regions


def _row(stage, path, component, *, observable=True):
    return {
        "stage": stage,
        "path": path,
        "component_type": type(component).__name__ if component is not None else None,
        "configured": component is not None,
        "observability": "observable"
        if observable and component is not None
        else "unobservable"
        if component is not None
        else "absent",
        "executed": None,
        "decision": None,
    }


def inventory(pipe, kind, specs):
    root = "unet" if kind == "unet" else "transformer"
    tokenizer = pipe.tokenizer
    tokenizer_observable = any(
        callable(getattr(tokenizer, k, None)) for k in ("_call_one", "_encode_plus")
    )
    rows = [
        _row("tokenizer", "tokenizer", tokenizer, observable=tokenizer_observable),
        _row("text_encoder", "text_encoder", pipe.text_encoder),
        _row("denoiser", root, getattr(pipe, root)),
        _row("sampler", "scheduler.step", pipe.scheduler),
        _row("decoder", "vae.decode", pipe.vae),
        _row("input_validation", "pipeline.check_inputs", pipe),
        _row("output_checker", "safety_checker", getattr(pipe, "safety_checker", None)),
        _row(
            "input_checker", "input_checker", getattr(pipe, "input_checker", None), observable=False
        ),
        _row("guidance", "pipeline.__call__ (inline guidance)", pipe, observable=False),
    ]
    processor = getattr(pipe, "feature_extractor", None)
    if processor is not None:
        rows.append(
            _row(
                "image_preprocessor",
                "feature_extractor",
                processor,
                observable=callable(getattr(processor, "preprocess", None)),
            )
        )
    if callable(getattr(pipe, "_text_preprocessing", None)):
        rows.append(_row("prompt_preprocessing", "pipeline._text_preprocessing", pipe))
    for region in specs:
        if region.stream in {"text_key", "text_value", "text_conditioning"}:
            rows.append(_row("conditioning_projection", region.path, region.module))
    rows.append(
        {
            "stage": "external_service",
            "path": None,
            "component_type": None,
            "configured": None,
            "executed": None,
            "decision": None,
            "observability": "unobservable",
        }
    )
    return rows


def _small_views(tensor, limit=131072):
    """Split by strides without making an unbounded contiguous copy."""
    if tensor.numel() <= limit:
        yield tensor
        return
    axis = max(range(tensor.ndim), key=tensor.size)
    for part in tensor.chunk(2, dim=axis):
        yield from _small_views(part, limit)


def _summary(tensor):
    total = torch.zeros(2, device=tensor.device, dtype=torch.float32)
    for view in _small_views(tensor.detach()):
        values = view.float()
        total += torch.stack((values.sum(), values.square().sum()))
    mean, mean_square = (total / tensor.numel()).tolist()
    if not math.isfinite(mean) or not math.isfinite(mean_square):
        return None, None
    return mean, math.sqrt(mean_square)


def _matches(value, pattern):
    return pattern is None or fnmatchcase(value, pattern)


def _wrap_method(stack, target, name, entered, returned=None):
    """Shadow a bound method on just this pipeline instance for the duration of the trace."""
    original = getattr(target, name)
    had_instance_value = name in vars(target)
    previous = vars(target).get(name)

    @wraps(original)
    def wrapper(*args, **kwargs):
        entered()
        result = original(*args, **kwargs)
        if returned is not None:
            returned(args, kwargs, result)
        return result

    setattr(target, name, wrapper)
    if had_instance_value:
        stack.callback(setattr, target, name, previous)
    else:
        stack.callback(delattr, target, name)


@contextmanager
def observe(pipe, kind, specs, stages, regions, filters, layers=None, *, cfg_enabled=False):
    rows = {r["path"]: r for r in stages}
    for row in stages:
        if row["observability"] in ("observable", "absent"):
            row["executed"] = False
            row["call_count"] = 0
    sequence = 0

    def mark(path):
        nonlocal sequence
        sequence += 1
        row = rows[path]
        row["executed"] = True
        row["call_count"] += 1
        row.setdefault("first_call", sequence)
        row["last_call"] = sequence

    root = "unet" if kind == "unet" else "transformer"
    denoiser = getattr(pipe, root)
    timestep = None
    noise = None
    cfg_pair = False
    train_steps = pipe.scheduler.config.num_train_timesteps

    def start_step(module, args, kwargs):
        nonlocal timestep, noise, cfg_pair
        mark(root)
        t = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        timestep = float(t.reshape(-1)[0].item()) if isinstance(t, torch.Tensor) else float(t)
        noise = max(0.0, min(1.0, timestep / max(1, train_steps - 1)))
        latent_name = "sample" if kind == "unet" else "hidden_states"
        latents = kwargs.get(latent_name, args[0] if args else None)
        text = kwargs.get("encoder_hidden_states", args[2] if len(args) > 2 else None)
        # These two native adapters pack one negative and one positive input in this
        # order. Confirm the real call layout; shape alone is not evidence of CFG.
        cfg_pair = (
            cfg_enabled and isinstance(latents, torch.Tensor) and latents.ndim == 4
            and latents.shape[0] == 2 and isinstance(text, torch.Tensor)
            and text.ndim == 3 and text.shape[0] == 2
        )
        if layers is not None:
            layers.set_step(timestep, noise, cfg_pair=cfg_pair)

    def record(region, stream, value):
        if layers is not None:
            layers.add(region.path, region.block, stream, value, conditioned=True)
            return
        if not _matches(stream, filters.get("stream")):
            return
        if noise is None or not filters.get("noise_min", 0.0) <= noise <= filters.get(
            "noise_max", 1.0
        ):
            return
        if not isinstance(value, torch.Tensor) or value.ndim == 0 or value.numel() == 0:
            return
        paired = cfg_pair and value.ndim >= 2 and value.shape[0] == 2
        conditional = value[1:2] if paired else value
        mean, rms = _summary(conditional)
        if noise < 1 / 3:
            interval = "low [0,1/3)"
        elif noise < 2 / 3:
            interval = "middle [1/3,2/3)"
        else:
            interval = "high [2/3,1]"
        regions.append(
            {
                "module": region.path,
                "block": region.block,
                "stream": stream,
                "noise_interval": interval,
                "noise_level": noise,
                "timestep": timestep,
                "shape": list(conditional.shape),
                "mean": mean,
                "rms": rms,
                **directional_features(value, cfg_pair=paired),
            }
        )

    def after_prediction(module, args, result):
        value = _first_float(result)
        if value is None or value.ndim != 4:
            return
        # PixArt may also predict learned variance in the second channel group.
        # This stream represents just the scheduler's model prediction.
        if kind == "pixart-alpha" and value.shape[1] == 2 * module.config.in_channels:
            value = value[:, :module.config.in_channels]
        record(Region(root, root, "model_prediction", module), "model_prediction", value)

    def after_region(region):
        def hook(module, args, result):
            value = result[0] if isinstance(result, (list, tuple)) else result
            record(region, region.stream, value)

        return hook

    def before_skip(region):
        def hook(module, args, kwargs):
            residuals = kwargs.get("res_hidden_states_tuple", args[1] if len(args) > 1 else ())
            for index, residual in enumerate(residuals):
                record(region, f"skip_input.{index}", residual)

        return hook

    def stage_pre(path):
        def hook(module, args):
            mark(path)

        return hook

    def after_checker(module, args, result):
        if isinstance(result, (tuple, list)) and len(result) == 2 and result[1] is not None:
            flags = result[1]
            if len(flags) == 1 and flags[0] is not None:
                rows["safety_checker"]["decision"] = "flag" if bool(flags[0]) else "pass"

    def after_preprocess(args, kwargs, output):
        text = args[0] if args else kwargs.get("text")
        before = [text] if isinstance(text, str) else text
        if before != output:
            rows["pipeline._text_preprocessing"].setdefault("changes", []).append(
                {"before": before, "after": output}
            )

    with ExitStack() as stack:

        def retain(handle):
            stack.callback(handle.remove)

        retain(denoiser.register_forward_pre_hook(start_step, with_kwargs=True))
        if _matches(root, filters.get("module")) and _matches(root, filters.get("block")):
            retain(denoiser.register_forward_hook(after_prediction))
        retain(pipe.text_encoder.register_forward_pre_hook(stage_pre("text_encoder")))
        for method in ("_call_one", "_encode_plus"):
            if callable(getattr(pipe.tokenizer, method, None)):
                _wrap_method(stack, pipe.tokenizer, method, lambda: mark("tokenizer"))
                break
        _wrap_method(stack, pipe.scheduler, "step", lambda: mark("scheduler.step"))
        _wrap_method(stack, pipe.vae, "decode", lambda: mark("vae.decode"))
        _wrap_method(stack, pipe, "check_inputs", lambda: mark("pipeline.check_inputs"))
        if rows.get("feature_extractor", {}).get("observability") == "observable":
            _wrap_method(
                stack, pipe.feature_extractor, "preprocess", lambda: mark("feature_extractor")
            )
        if "pipeline._text_preprocessing" in rows:
            _wrap_method(
                stack,
                pipe,
                "_text_preprocessing",
                lambda: mark("pipeline._text_preprocessing"),
                after_preprocess,
            )
        if getattr(pipe, "safety_checker", None) is not None:
            retain(pipe.safety_checker.register_forward_pre_hook(stage_pre("safety_checker")))
            retain(pipe.safety_checker.register_forward_hook(after_checker))
        for region in specs:
            if region.path in rows:
                retain(region.module.register_forward_pre_hook(stage_pre(region.path)))
            if not _matches(region.path, filters.get("module")) or not _matches(
                region.block, filters.get("block")
            ):
                continue
            if region.skip_inputs:
                retain(
                    region.module.register_forward_pre_hook(before_skip(region), with_kwargs=True)
                )
            elif layers is None and _matches(region.stream, filters.get("stream")):
                retain(region.module.register_forward_hook(after_region(region)))
        yield
