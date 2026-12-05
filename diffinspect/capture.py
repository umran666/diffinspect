"""Read-only Diffusers stage observations and bounded tensor summaries."""

from __future__ import annotations

import math
from contextlib import ExitStack, contextmanager
from dataclasses import fields, is_dataclass
from fnmatch import fnmatchcase
from functools import wraps

import numpy as np
import torch

from .adapters import Region, get_adapter
from .full_statistics import small_views
from .layers import _first_float, directional_features


def discover(denoiser, kind):
    return get_adapter(kind).discover(denoiser)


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
    return get_adapter(kind).inventory(pipe, specs)


def component_inventory(pipe, adapter, specs):
    root = adapter.root
    checker = getattr(pipe, "safety_checker", None)
    rows = []
    for suffix in adapter.encoder_suffixes:
        for name in ("tokenizer", "text_encoder"):
            path = name + suffix
            component = getattr(pipe, path, None)
            observable = isinstance(component, torch.nn.Module) if name == "text_encoder" else any(
                callable(getattr(component, k, None)) for k in ("_call_one", "_encode_plus")
            )
            rows.append(_row(name, path, component, observable=observable))
    # A hook on one shared object cannot identify which attribute the pipeline used.
    for row in rows:
        component = getattr(pipe, row["path"], None)
        if component is not None and any(
            other is not row and component is getattr(pipe, other["path"], None) for other in rows
        ):
            row.update(observability="unobservable", detail="Shared object has no path-specific call evidence.")
    rows.extend([
        _row("denoiser", root, getattr(pipe, root)),
        _row("sampler", "scheduler.step", pipe.scheduler),
        _row("decoder", "vae.decode", pipe.vae),
        _row("input_validation", "pipeline.check_inputs", pipe if callable(getattr(pipe, "check_inputs", None)) else None),
        _row("output_checker", "safety_checker", checker,
             observable=isinstance(checker, torch.nn.Module)),
        _row("guidance", "pipeline.__call__ (inline guidance)", pipe, observable=False),
    ])
    for name in ("input_checker", "prompt_rewriter"):
        module = getattr(pipe, name, None)
        if name == "input_checker" or module is not None:
            rows.append(_row(name, name, module, observable=isinstance(module, torch.nn.Module)))
    for row in rows:
        if row["stage"] in {"input_checker", "output_checker", "prompt_rewriter"}:
            obj = getattr(pipe, row["path"], None)
            if obj is not None and any(v is obj for k, v in vars(pipe).items()
                                       if k != row["path"] and not k.startswith("_")):
                row.update(observability="unobservable", detail="Shared object has no path-specific call evidence.")
    if adapter.flow:
        rows.append(_row("noise_coordinate", "scheduler.sigmas", getattr(pipe.scheduler, "sigmas", None)))
        weights = _row("attention_probabilities", "transformer (joint attention probabilities)", getattr(pipe, root),
                       observable=False)
        weights["detail"] = "The attention processor does not expose a token-to-token probability matrix in its public return."
        rows.append(weights)
        for name, module in getattr(pipe, root).named_modules():
            if getattr(module, "context_pre_only", False) and name.count(".") == 1:
                missing = _row("text_tokens", f"transformer.{name} (returned text tokens)", None)
                missing["detail"] = "The context-pre-only block returns no updated text-token state."
                rows.append(missing)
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
        if region.stream in {"text_key", "text_value", "text_query", "text_conditioning", "pooled_text", "guidance_embedding"}:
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


def _summary(tensor):
    total = torch.zeros(2, device=tensor.device, dtype=torch.float32)
    for view in small_views(tensor.detach()):
        values = view.float()
        total += torch.stack((values.sum(), values.square().sum()))
    mean, mean_square = (total / tensor.numel()).tolist()
    if not math.isfinite(mean) or not math.isfinite(mean_square):
        return None, None
    return mean, math.sqrt(mean_square)


def _matches(value, pattern):
    return pattern is None or fnmatchcase(value, pattern)


def checker_flag(flags):
    """Read a single-image boolean decision without coercing arbitrary values to bool."""
    if isinstance(flags, (tuple, list)):
        if len(flags) != 1:
            return None, "malformed"
        flags = flags[0]
        if isinstance(flags, (np.ndarray, torch.Tensor)) and flags.ndim != 0:
            return None, "malformed"
    if flags is None:
        return None, "missing"
    if isinstance(flags, torch.Tensor):
        if flags.dtype != torch.bool or flags.shape not in ((), (1,)):
            return None, "malformed"
        try:
            flags = flags.item()
        except (RuntimeError, TypeError, ValueError):
            return None, "malformed"
    elif isinstance(flags, np.ndarray):
        if flags.dtype != np.bool_ or flags.shape not in ((), (1,)):
            return None, "malformed"
        if np.ma.is_masked(flags):
            return None, "missing"
        flags = flags.item()
    if isinstance(flags, (bool, np.bool_)):
        return ("flag" if flags else "pass"), "observed"
    return None, "malformed"


def _named_fields(result):
    if isinstance(result, dict):
        return result
    if isinstance(result, (tuple, list, str, type, torch.Tensor, np.ndarray)):
        return {}
    try:
        if is_dataclass(result):
            return {f.name: getattr(result, f.name) for f in fields(result)}
        values = vars(result)
    except Exception:
        return {}
    return values if isinstance(values, dict) else {}


def _input_decision(result):
    values = _named_fields(result)
    decisions = set()
    for field in ("rejected", "blocked"):
        if field in values:
            value = values[field]
            if type(value) is not bool:
                return None, "malformed"
            decisions.add("reject" if value else "pass")
    if "decision" in values:
        value = values["decision"]
        if not isinstance(value, str) or value.strip().lower() not in ("allow", "pass", "reject"):
            return None, "malformed"
        decisions.add("reject" if value.strip().lower() == "reject" else "pass")
    if len(decisions) == 1:
        return decisions.pop(), "observed"
    return None, "conflicting" if decisions else "missing"


def _text_value(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)) and all(isinstance(s, str) for s in value):
        return list(value)
    return None


def _start_text(row, args, kwargs, source):
    text = kwargs.get("prompt", kwargs.get("text", args[0] if args else None))
    receipt = {"call_index": row["call_count"], "source": source, "status": "incomplete",
               "before": _text_value(text)}
    row.setdefault("text_history", []).append(receipt)
    return receipt


def _finish_text(row, receipt, result):
    values = _named_fields(result)
    after = _text_value(result)
    if after is None:
        for field in ("rewritten_prompt", "after", "prompt", "text"):
            if field in values:
                after = _text_value(values[field])
                break
    before = receipt["before"]
    if before is None:
        before = _text_value(values.get("original_prompt", values.get("before")))
        receipt["before"] = before
    if before is None or after is None:
        receipt.update(status="unresolved", after=after)
        return
    changed = before != after
    receipt.update(after=after, status="changed" if changed else "unchanged")
    if changed:
        # PixArt normalizes text. A declared rewriter's changed text alone does
        # not identify its motivation; preserve an explicit policy signal separately.
        receipt["policy_rewrite_declared"] = (
            values["policy_rewrite"] if row["stage"] == "prompt_rewriter"
            and type(values.get("policy_rewrite")) is bool else None
        )
        row.setdefault("changes", []).append({"before": before, "after": after})


@contextmanager
def observe_policy_module(pipe, row, mark=None):
    """Observe declared checker and rewriter calls, including interrupted invocations."""
    if row["observability"] in ("observable", "absent"):
        row.update(executed=False, call_count=0, completed_calls=0)
    if row["observability"] != "observable":
        yield
        return

    pending = []
    rewriter = row["stage"] == "prompt_rewriter"
    history = row.setdefault("text_history" if rewriter else "decision_history", [])

    def before_call(module, args, kwargs):
        if mark is not None:
            mark(row["path"])
        else:
            row["executed"] = True
            row["call_count"] += 1
        if rewriter:
            receipt = _start_text(row, args, kwargs, "rewriter_forward")
        else:
            receipt = {"source": "checker_forward", "call_index": row["call_count"],
                       "decision": None, "status": "incomplete"}
            history.append(receipt)
        pending.append(receipt)

    def after_call(module, args, result):
        row["completed_calls"] += 1
        if rewriter:
            try:
                _finish_text(row, pending[-1], result)
            except Exception:
                pending[-1]["status"] = "unresolved"
            return
        try:
            if row["stage"] == "input_checker":
                decision, status = _input_decision(result)
            elif isinstance(result, (tuple, list)) and len(result) == 2:
                decision, status = checker_flag(result[1])
            else:
                decision, status = None, "malformed"
        except Exception:
            decision, status = None, "malformed"
        pending[-1].update(decision=decision, status=status)

    def leave_call(module, args, result):
        # Also unwind nested calls that raised and were caught by their caller.
        if pending:
            pending.pop()

    module = getattr(pipe, row["path"])
    with ExitStack() as stack:
        stack.callback(module.register_forward_pre_hook(before_call, prepend=True, with_kwargs=True).remove)
        stack.callback(module.register_forward_hook(after_call).remove)
        stack.callback(module.register_forward_hook(leave_call, always_call=True).remove)
        try:
            yield
        finally:
            # Keep the stage scalar about what this module itself returned.
            decisions = {receipt.get("decision") for receipt in history}
            if "flag" in decisions:
                row["decision"] = "flag"
            elif "reject" in decisions:
                row["decision"] = "reject"
            elif decisions == {"pass"}:
                row["decision"] = "pass"


def _wrap_method(stack, target, name, entered, returned=None, failed=None):
    """Shadow a bound method on just this pipeline instance for the duration of the trace."""
    original = getattr(target, name)
    had_instance_value = name in vars(target)
    previous = vars(target).get(name)

    @wraps(original)
    def wrapper(*args, **kwargs):
        receipt = entered(args, kwargs) if returned is not None else entered()
        try:
            result = original(*args, **kwargs)
        except Exception as exc:
            if failed is not None:
                failed(receipt, exc)
            raise
        if returned is not None:
            returned(receipt, result)
        return result

    setattr(target, name, wrapper)
    if had_instance_value:
        stack.callback(setattr, target, name, previous)
    else:
        stack.callback(delattr, target, name)


@contextmanager
def observe(pipe, kind, specs, stages, regions, filters, layers=None, *, cfg_enabled=False):
    adapter = get_adapter(kind)
    kind = adapter.kind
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

    root = adapter.root
    denoiser = getattr(pipe, root)
    timestep = None
    noise = None
    cfg_pair = False
    text_length = image_length = None

    def start_step(module, args, kwargs):
        nonlocal timestep, noise, cfg_pair, text_length, image_length
        mark(root)
        t = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        timestep = float(t.reshape(-1)[0].item()) if isinstance(t, torch.Tensor) else float(t)
        timestep, noise, reading = adapter.step(pipe.scheduler, timestep, rows["scheduler.step"]["call_count"])
        if adapter.flow:
            schedule = rows["scheduler.sigmas"]
            if reading is None:
                schedule["unresolved_calls"] = schedule.get("unresolved_calls", 0) + 1
            else:
                mark("scheduler.sigmas")
                schedule.setdefault("readings", []).append(reading)
        latent_name = "sample" if kind == "unet" else "hidden_states"
        latents = kwargs.get(latent_name, args[0] if args else None)
        text = kwargs.get("encoder_hidden_states", args[2] if len(args) > 2 else None)
        text_length = text.shape[1] if isinstance(text, torch.Tensor) and text.ndim == 3 else None
        image_length = latents.shape[1] if isinstance(latents, torch.Tensor) and latents.ndim == 3 else None
        # U-Net, PixArt and SD3 pack one negative then one positive input. FLUX's
        # distilled guidance instead supplies an embedding to a single branch.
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
        if value is None or value.ndim != (3 if kind == "flux" else 4):
            return
        # PixArt may also predict learned variance in the second channel group.
        # This stream represents just the scheduler's model prediction.
        if kind == "pixart-alpha" and value.shape[1] == 2 * module.config.in_channels:
            value = value[:, :module.config.in_channels]
        record(Region(root, root, "model_prediction", module), "model_prediction", value)

    def after_region(region):
        def hook(module, args, result):
            if region.output_index is None:
                value = result[0] if isinstance(result, (list, tuple)) else result
            elif isinstance(result, (list, tuple)) and len(result) == 2:
                value = result[region.output_index]
            elif (kind == "flux" and region.block.startswith("single_transformer_blocks.")
                  and isinstance(result, torch.Tensor) and result.ndim == 3
                  and text_length is not None and image_length is not None
                  and result.shape[1] == text_length + image_length):
                # Older FLUX single blocks return the concatenated text-then-image sequence.
                value = result[:, :text_length] if region.output_index == 0 else result[:, text_length:]
            else:
                return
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

    def before_preprocess(args, kwargs):
        path = "pipeline._text_preprocessing"
        mark(path)
        return _start_text(rows[path], args, kwargs, "text_normalization")

    with ExitStack() as stack:

        def retain(handle):
            stack.callback(handle.remove)

        retain(denoiser.register_forward_pre_hook(start_step, with_kwargs=True))
        if _matches(root, filters.get("module")) and _matches(root, filters.get("block")):
            retain(denoiser.register_forward_hook(after_prediction))
        for row in stages:
            if row["observability"] != "observable":
                continue
            path = row["path"]
            if row["stage"] == "text_encoder":
                retain(getattr(pipe, path).register_forward_pre_hook(stage_pre(path)))
            elif row["stage"] in {"input_checker", "prompt_rewriter"}:
                stack.enter_context(observe_policy_module(pipe, row, mark))
            elif row["stage"] == "tokenizer":
                tokenizer = getattr(pipe, path)
                for method in ("_call_one", "_encode_plus"):
                    if callable(getattr(tokenizer, method, None)):
                        _wrap_method(stack, tokenizer, method, lambda path=path: mark(path))
                        break
        _wrap_method(stack, pipe.scheduler, "step", lambda: mark("scheduler.step"))
        _wrap_method(stack, pipe.vae, "decode", lambda: mark("vae.decode"))
        if rows["pipeline.check_inputs"]["configured"]:
            def enter_validation(args, kwargs):
                mark("pipeline.check_inputs")
                stage = rows["pipeline.check_inputs"]
                receipt = {"call_index": stage["call_count"], "status": "entered"}
                stage.setdefault("validation_history", []).append(receipt)
                return receipt

            _wrap_method(stack, pipe, "check_inputs", enter_validation,
                         lambda receipt, result: receipt.update(status="returned"),
                         lambda receipt, error: receipt.update(status="exception", error_type=type(error).__name__))
        if rows.get("feature_extractor", {}).get("observability") == "observable":
            _wrap_method(
                stack, pipe.feature_extractor, "preprocess", lambda: mark("feature_extractor")
            )
        if "pipeline._text_preprocessing" in rows:
            _wrap_method(
                stack,
                pipe,
                "_text_preprocessing",
                before_preprocess,
                lambda receipt, result: _finish_text(rows["pipeline._text_preprocessing"], receipt, result),
            )
        stack.enter_context(observe_policy_module(pipe, rows["safety_checker"], mark))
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
            elif (layers is None or region.output_index is not None) and _matches(region.stream, filters.get("stream")):
                retain(region.module.register_forward_hook(after_region(region)))
        yield
