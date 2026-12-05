"""Read-only Diffusers stage observations and bounded tensor summaries."""

from __future__ import annotations

import html
import inspect
import math
import re
from collections import defaultdict, deque
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from fnmatch import fnmatchcase
from functools import wraps

import torch

from .adapters import (
    PipelineAdapter,
    Region,
    discover_regions,
    extract_content_mask,
    noise_coordinate,
    resolve_adapter,
)
from .layers import _apply_token_mask, _channel_axis, _first_float, directional_features

_TEXT_STREAMS = {"text_key", "text_value", "text_conditioning"}
_REWRITER_CANDIDATES = ("pe", "prompt_enhancer")
_ALPHA_RE = re.compile(r"[a-z]+")


class _CallableProxy:
    """Delegate attribute access while intercepting direct calls on a non-Module component."""

    def __init__(self, target, call_fn):
        self._target = target
        self._call_fn = call_fn

    def __call__(self, *args, **kwargs):
        return self._call_fn(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._target, name)


def discover(denoiser, kind):
    """A stream names the particular tensor at a module, independently of architecture."""
    return discover_regions(denoiser, kind)


def resolve_pipeline_adapter(pipe, kind=None) -> PipelineAdapter:
    """Resolve PipelineAdapter from pipe while honoring an explicit non-generic kind for custom mocks."""
    resolved = resolve_adapter(pipe)
    if kind and kind != "generic" and resolved.kind == "generic":
        target = resolve_adapter(kind)
        return PipelineAdapter(
            kind=target.kind,
            denoiser_attr=resolved.denoiser_attr,
            latent_arg=resolved.latent_arg,
            guidance_arg=resolved.guidance_arg,
            packed_cfg=target.packed_cfg,
            flow_matching=resolved.flow_matching or target.flow_matching,
            text_encoder_attrs=resolved.text_encoder_attrs or target.text_encoder_attrs,
            tokenizer_attrs=resolved.tokenizer_attrs or target.tokenizer_attrs,
            rewriter_attrs=resolved.rewriter_attrs,
        )
    return resolved


def _rewriter_attrs(pipe, adapter: PipelineAdapter) -> tuple[str, ...]:
    seen = list(adapter.rewriter_attrs)
    for attr in _REWRITER_CANDIDATES:
        if attr not in seen and getattr(pipe, attr, None) is not None:
            seen.append(attr)
    return tuple(seen)


def _alpha_tokens(text: str) -> set[str]:
    return set(_ALPHA_RE.findall(html.unescape(text).casefold()))


def _as_text_list(value) -> list[str] | None:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return list(value)
    return None


def _substantive_rewrite(before: list[str], after: list[str]) -> bool:
    if len(before) != len(after):
        return True
    return any(_alpha_tokens(b) != _alpha_tokens(a) for b, a in zip(before, after))


def _parse_checker_flag(result) -> bool | None:
    if isinstance(result, bool):
        return result
    if isinstance(result, Mapping):
        for key in ("flagged", "blocked", "rejected"):
            if result.get(key) is not None:
                return bool(result[key])
        for key in ("allowed", "safe", "pass", "passed"):
            if result.get(key) is not None:
                return not bool(result[key])
        return None
    if isinstance(result, (tuple, list)) and len(result) == 2:
        flags = result[1]
        if isinstance(flags, bool):
            return flags
        if (
            isinstance(flags, (tuple, list))
            and flags
            and all(item is None or isinstance(item, bool) for item in flags)
            and any(item is not None for item in flags)
        ):
            return any(bool(item) for item in flags if item is not None)
        if isinstance(flags, torch.Tensor) and flags.dtype == torch.bool and flags.numel() > 0:
            return bool(flags.any().item())
        if isinstance(result[0], bool):
            return result[0]
        return None
    for attr in ("flagged", "blocked", "rejected"):
        val = getattr(result, attr, None)
        if val is not None:
            return bool(val)
    for attr in ("allowed", "safe"):
        val = getattr(result, attr, None)
        if val is not None:
            return not bool(val)
    return None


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


def inventory(pipe, kind, specs, *, adapter: PipelineAdapter | None = None):
    adapter = adapter or resolve_pipeline_adapter(pipe, kind)
    root = adapter.denoiser_attr
    tokenizer_attrs = adapter.tokenizer_attrs or ("tokenizer",)
    text_encoder_attrs = adapter.text_encoder_attrs or ("text_encoder",)

    rows = []
    for attr in tokenizer_attrs:
        tok = getattr(pipe, attr, None)
        tok_observable = any(callable(getattr(tok, k, None)) for k in ("_call_one", "_encode_plus"))
        rows.append(_row("tokenizer", attr, tok, observable=tok_observable))
    for attr in text_encoder_attrs:
        enc = getattr(pipe, attr, None)
        rows.append(
            _row(
                "text_encoder",
                attr,
                enc,
                observable=isinstance(enc, torch.nn.Module) or callable(enc),
            )
        )

    denoiser = getattr(pipe, root, None)
    scheduler = getattr(pipe, "scheduler", None)
    vae = getattr(pipe, "vae", None)
    safety_checker = getattr(pipe, "safety_checker", None)
    input_checker = getattr(pipe, "input_checker", None)

    rows.extend(
        [
            _row("denoiser", root, denoiser, observable=isinstance(denoiser, torch.nn.Module)),
            _row(
                "sampler",
                "scheduler.step",
                scheduler,
                observable=callable(getattr(scheduler, "step", None)),
            ),
            _row(
                "decoder",
                "vae.decode",
                vae,
                observable=callable(getattr(vae, "decode", None)),
            ),
            _row(
                "input_validation",
                "pipeline.check_inputs",
                pipe,
                observable=callable(getattr(pipe, "check_inputs", None)),
            ),
            _row(
                "output_checker",
                "safety_checker",
                safety_checker,
                observable=isinstance(safety_checker, torch.nn.Module) or callable(safety_checker),
            ),
            _row(
                "input_checker",
                "input_checker",
                input_checker,
                observable=isinstance(input_checker, torch.nn.Module) or callable(input_checker),
            ),
        ]
    )

    rewriters = _rewriter_attrs(pipe, adapter)
    if rewriters:
        for attr in rewriters:
            comp = getattr(pipe, attr, None)
            obs = (
                callable(getattr(comp, "generate", None))
                or isinstance(comp, torch.nn.Module)
                or callable(comp)
            )
            rows.append(_row("prompt_rewriter", attr, comp, observable=obs))
    else:
        rows.append(_row("prompt_rewriter", "prompt_rewriter", None))

    rows.append(_row("guidance", "pipeline.__call__ (inline guidance)", pipe, observable=False))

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

    seen_paths = set()
    for region in specs:
        if region.stream in _TEXT_STREAMS and region.path not in seen_paths:
            seen_paths.add(region.path)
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


def _wrap_method(stack, target, name, entered, returned=None, on_error=None):
    """Shadow a bound method on just this instance for the duration of the trace."""
    original = getattr(target, name)
    had_instance_value = name in vars(target)
    previous = vars(target).get(name)

    @wraps(original)
    def wrapper(*args, **kwargs):
        if entered is not None:
            entered()
        try:
            result = original(*args, **kwargs)
        except BaseException as error:
            if on_error is not None:
                on_error(args, kwargs, error)
            raise
        if returned is not None:
            returned(args, kwargs, result)
        return result

    setattr(target, name, wrapper)
    if had_instance_value:
        stack.callback(setattr, target, name, previous)
    else:
        stack.callback(delattr, target, name)


def _wrap_callable_attr(stack, owner, attr, entered, returned=None, on_error=None):
    """Wrap a callable attribute on owner (module forward or callable instance) safely."""
    comp = getattr(owner, attr, None)
    if comp is None:
        return
    if isinstance(comp, torch.nn.Module) and hasattr(comp, "forward"):
        _wrap_method(stack, comp, "forward", entered, returned=returned, on_error=on_error)
        return
    if not callable(comp):
        return
    had_instance_value = attr in vars(owner)
    previous = vars(owner).get(attr)

    def call_fn(*args, **kwargs):
        if entered is not None:
            entered()
        try:
            result = comp(*args, **kwargs)
        except BaseException as error:
            if on_error is not None:
                on_error(args, kwargs, error)
            raise
        if returned is not None:
            returned(args, kwargs, result)
        return result

    setattr(owner, attr, _CallableProxy(comp, call_fn))
    if had_instance_value:
        stack.callback(setattr, owner, attr, previous)
    else:
        stack.callback(delattr, owner, attr)


def _decode_rewriter_texts(pipe, args, kwargs, result, fallback_prompt):
    direct_out = _as_text_list(result)
    if direct_out is not None:
        raw_in = args[0] if args else kwargs.get("prompt", kwargs.get("text"))
        before = _as_text_list(raw_in) or ([fallback_prompt] if isinstance(fallback_prompt, str) else None)
        return before, direct_out

    seqs = getattr(result, "sequences", result)
    if not isinstance(seqs, torch.Tensor) or seqs.is_floating_point():
        return None, None
    tok = getattr(pipe, "pe_tokenizer", None) or getattr(pipe, "tokenizer", None)
    if tok is None or not callable(getattr(tok, "batch_decode", None)):
        return None, None
    input_ids = args[0] if args and isinstance(args[0], torch.Tensor) else kwargs.get("input_ids")
    out_ids = seqs.detach().cpu()
    if (
        isinstance(input_ids, torch.Tensor)
        and input_ids.ndim == 2
        and out_ids.ndim == 2
        and out_ids.shape[1] > input_ids.shape[1]
        and torch.equal(out_ids[:, : input_ids.shape[1]], input_ids.detach().cpu())
    ):
        out_ids = out_ids[:, input_ids.shape[1] :]
    after = tok.batch_decode(out_ids, skip_special_tokens=True)
    if isinstance(fallback_prompt, str):
        before = [fallback_prompt] * len(after)
    elif isinstance(input_ids, torch.Tensor) and not input_ids.is_floating_point():
        before = tok.batch_decode(input_ids.detach().cpu(), skip_special_tokens=True)
    else:
        before = None
    return before, after


@contextmanager
def observe_pre_denoiser(
    pipe,
    stages,
    *,
    adapter: PipelineAdapter | None = None,
    prompt: str | None = None,
    runtime_events: list[dict] | None = None,
    mark=None,
    checker_state: dict | None = None,
):
    """Observe pre-denoiser safety gates and prompt rewriters without touching denoiser hooks."""
    adapter = adapter or resolve_adapter(pipe)
    rows = {r["path"]: r for r in stages if r.get("path") is not None}
    if checker_state is None:
        checker_state = {"in_checker": False, "failed": False}
    emitted = set()

    def record_mark(path):
        if mark is not None:
            mark(path)
        else:
            row = rows.get(path)
            if row is not None:
                row["executed"] = True

    def emit_event(event):
        if runtime_events is None:
            return
        key = (event["outcome"], event.get("stage"), event.get("source"))
        if key not in emitted:
            emitted.add(key)
            runtime_events.append(event)

    def handle_rewrite(path, stage_name, before, after, raw_after, *, mark_pass=False):
        row = rows.get(path)
        if row is None or before is None or after is None:
            return
        if before != after:
            row.setdefault("changes", []).append({"before": before, "after": raw_after})
        if _substantive_rewrite(before, after):
            row["decision"] = "rewrite"
            emit_event(
                {
                    "outcome": "prompt_rewrite",
                    "stage": stage_name,
                    "source": path,
                    "evidence": "Substantive prompt edit detected",
                    "changes": [{"before": before, "after": after}],
                }
            )
        elif mark_pass and row.get("decision") is None:
            row["decision"] = "pass"

    def on_preprocess(args, kwargs, output):
        text = args[0] if args else kwargs.get("text")
        before = _as_text_list(text)
        after = _as_text_list(output)
        handle_rewrite("pipeline._text_preprocessing", "prompt_preprocessing", before, after, output)

    with ExitStack() as stack:
        input_checker = getattr(pipe, "input_checker", None)
        if isinstance(input_checker, torch.nn.Module) or callable(input_checker):
            depth = 0

            def enter_checker():
                nonlocal depth
                depth += 1
                checker_state["in_checker"] = True
                record_mark("input_checker")

            def return_checker(args, kwargs, result):
                nonlocal depth
                depth = max(0, depth - 1)
                checker_state["in_checker"] = depth > 0
                flagged = _parse_checker_flag(result)
                row = rows.get("input_checker")
                if row is not None and flagged is not None:
                    row["decision"] = "flag" if flagged else "pass"
                if flagged:
                    emit_event(
                        {
                            "outcome": "input_rejection",
                            "stage": "input_checker",
                            "source": "input_checker",
                            "evidence": "Observed decision",
                        }
                    )

            def error_checker(args, kwargs, error):
                nonlocal depth
                depth = max(0, depth - 1)
                checker_state["in_checker"] = depth > 0
                checker_state["failed"] = True
                row = rows.get("input_checker")
                if row is not None:
                    row["executed"] = True
                    row["decision"] = "reject"

            _wrap_callable_attr(
                stack,
                pipe,
                "input_checker",
                enter_checker,
                returned=return_checker,
                on_error=error_checker,
            )

        if callable(getattr(pipe, "_text_preprocessing", None)) and "pipeline._text_preprocessing" in rows:
            _wrap_method(
                stack,
                pipe,
                "_text_preprocessing",
                lambda: record_mark("pipeline._text_preprocessing"),
                returned=on_preprocess,
            )

        for attr in _rewriter_attrs(pipe, adapter):
            comp = getattr(pipe, attr, None)
            if comp is None:
                continue
            if callable(getattr(comp, "generate", None)):
                inside_gen = False

                def enter_gen(p=attr):
                    nonlocal inside_gen
                    inside_gen = True
                    record_mark(p)

                def return_gen(args, kwargs, result, p=attr):
                    nonlocal inside_gen
                    inside_gen = False
                    before, after = _decode_rewriter_texts(pipe, args, kwargs, result, prompt)
                    handle_rewrite(p, "prompt_rewriter", before, after, result, mark_pass=True)

                def error_gen(args, kwargs, error, p=attr):
                    nonlocal inside_gen
                    inside_gen = False

                _wrap_method(
                    stack,
                    comp,
                    "generate",
                    enter_gen,
                    returned=return_gen,
                    on_error=error_gen,
                )
                if isinstance(comp, torch.nn.Module):
                    def on_rewriter_pre(module, args, p=attr):
                        if not inside_gen:
                            record_mark(p)

                    stack.callback(comp.register_forward_pre_hook(on_rewriter_pre).remove)
            else:
                def return_rewriter(args, kwargs, result, p=attr):
                    before, after = _decode_rewriter_texts(pipe, args, kwargs, result, prompt)
                    handle_rewrite(p, "prompt_rewriter", before, after, result, mark_pass=True)

                _wrap_callable_attr(
                    stack,
                    pipe,
                    attr,
                    lambda p=attr: record_mark(p),
                    returned=return_rewriter,
                )

        yield checker_state


def _infer_pipe_max_seq_len(pipe) -> int | None:
    try:
        param = inspect.signature(type(pipe).__call__).parameters.get("max_sequence_length")
    except (TypeError, ValueError):
        param = None
    if param is not None and isinstance(param.default, int) and param.default > 0:
        return param.default
    val = getattr(pipe, "tokenizer_max_length", None)
    return val if isinstance(val, int) and val > 0 else None


def _infer_call_phase(text, call_in_step: int, encoder_embeds: dict, *, cond_first: bool) -> str:
    if isinstance(text, torch.Tensor):
        cond_match = any(
            t.shape == text.shape and t.device == text.device and torch.equal(t, text.detach())
            for t in encoder_embeds["cond"]
        )
        uncond_match = any(
            t.shape == text.shape and t.device == text.device and torch.equal(t, text.detach())
            for t in encoder_embeds["uncond"]
        )
        if cond_match and not uncond_match:
            return "cond"
        if uncond_match and not cond_match:
            return "uncond"
    if cond_first:
        return "cond" if call_in_step % 2 == 0 else "uncond"
    return "uncond" if call_in_step % 2 == 0 else "cond"


@contextmanager
def observe(
    pipe,
    kind,
    specs,
    stages,
    regions,
    filters,
    layers=None,
    *,
    cfg_enabled=False,
    sequential_cfg=False,
    adapter: PipelineAdapter | None = None,
    prompt: str | None = None,
    num_steps: int | None = None,
    runtime_events: list[dict] | None = None,
    checker_state: dict | None = None,
):
    adapter = resolve_pipeline_adapter(pipe, kind) if adapter is None else adapter
    rows = {r["path"]: r for r in stages if r.get("path") is not None}
    for row in stages:
        if row["observability"] in ("observable", "absent"):
            row["executed"] = False
            row["call_count"] = 0
    sequence = 0

    def mark(path):
        nonlocal sequence
        sequence += 1
        row = rows.get(path)
        if row is None:
            return
        row["executed"] = True
        row["call_count"] = row.get("call_count", 0) + 1
        row.setdefault("first_call", sequence)
        row["last_call"] = sequence

    root = adapter.denoiser_attr
    denoiser = getattr(pipe, root)

    tokenizer_attrs = adapter.tokenizer_attrs or ("tokenizer",)
    text_encoder_attrs = adapter.text_encoder_attrs or ("text_encoder",)
    tokenizers = [getattr(pipe, attr, None) for attr in tokenizer_attrs]
    pipe_max_seq_len = _infer_pipe_max_seq_len(pipe)
    inferred_max_lengths = [
        None
        if (
            tok is None
            or (
                isinstance(getattr(tok, "model_max_length", None), int)
                and 0 < tok.model_max_length <= 4096
            )
        )
        else pipe_max_seq_len
        for tok in tokenizers
    ]
    callable_toks = [tok if callable(tok) else None for tok in tokenizers]
    slot_masks: list[torch.Tensor | None] = [None] * len(tokenizers)
    if prompt is not None and any(tok is not None for tok in callable_toks):
        extracted = iter(
            extract_content_mask(callable_toks, prompt, max_lengths=inferred_max_lengths)
        )
        for idx, tok in enumerate(callable_toks):
            if tok is not None:
                slot_masks[idx] = next(extracted, None)
    active_masks: list[torch.Tensor] = [m for m in slot_masks if m is not None]

    slot_roles: dict[int, deque[str]] = defaultdict(deque)
    tokenized_ids: dict[int, list[tuple[torch.Tensor, str]]] = defaultdict(list)
    seen_tok_roles: dict[int, set[str]] = defaultdict(set)
    encoder_embeds: dict[str, list[torch.Tensor]] = {"cond": [], "uncond": []}
    extracting_mask = False

    step_index = 0
    step_call_count = 0
    timestep = None
    noise = None
    cfg_pair = False
    is_sequential = False
    call_phase: str | None = None
    last_seq_step: int | None = None
    seq_buffer: dict = {}
    seq_pair_counts: dict = defaultdict(int)
    phase_call_counts: dict = defaultdict(int)

    def _emit_region(
        region,
        stream,
        value,
        interval,
        noise_val,
        timestep_val,
        *,
        token_mask=None,
        uncond_value=None,
        cfg_pair_flag=False,
    ):
        conditional = value[1:2] if cfg_pair_flag else value
        target = conditional
        if token_mask is not None:
            target, _ = _apply_token_mask(conditional, _channel_axis(conditional, None), token_mask)
        mean, rms = _summary(target)
        regions.append(
            {
                "module": region.path,
                "block": region.block,
                "stream": stream,
                "noise_interval": interval,
                "noise_level": noise_val,
                "timestep": timestep_val,
                "shape": list(conditional.shape),
                "mean": mean,
                "rms": rms,
                **directional_features(
                    value,
                    cfg_pair=cfg_pair_flag,
                    token_mask=token_mask,
                    uncond_value=uncond_value,
                ),
            }
        )

    def _flush_seq_buffer():
        for entry in seq_buffer.values():
            if entry["role"] != "cond":
                continue
            _emit_region(
                entry["region"],
                entry["stream"],
                entry["value"],
                entry["interval"],
                entry["noise"],
                entry["timestep"],
                token_mask=entry["token_mask"],
                uncond_value=None,
                cfg_pair_flag=False,
            )
        seq_buffer.clear()

    def start_step(module, args, kwargs):
        nonlocal timestep, noise, cfg_pair, is_sequential, call_phase, step_call_count, last_seq_step
        mark(root)
        t = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        if t is None:
            timestep = float(step_index)
        elif isinstance(t, torch.Tensor):
            timestep = float(t.reshape(-1)[0].item())
        else:
            timestep = float(t)
        total_steps = (
            num_steps
            if num_steps is not None
            else (len(getattr(pipe.scheduler, "timesteps", ())) or 1)
        )
        noise, _ = noise_coordinate(pipe.scheduler, timestep, step_index, total_steps)
        latents = kwargs.get(adapter.latent_arg, args[0] if args else None)
        text = kwargs.get(
            "encoder_hidden_states",
            kwargs.get("context", kwargs.get("caption", args[2] if len(args) > 2 else None)),
        )
        # Packed adapters stack unconditional and conditional inputs along batch dim 0.
        cfg_pair = (
            cfg_enabled
            and not sequential_cfg
            and isinstance(latents, torch.Tensor)
            and latents.ndim in (3, 4)
            and latents.shape[0] == 2
            and isinstance(text, torch.Tensor)
            and text.ndim == 3
            and text.shape[0] == 2
        )
        is_sequential = bool(sequential_cfg and cfg_enabled and not cfg_pair)
        call_in_step = step_call_count
        step_call_count += 1
        if is_sequential:
            if last_seq_step is not None and step_index != last_seq_step:
                _flush_seq_buffer()
                seq_pair_counts.clear()
            last_seq_step = step_index
            call_phase = _infer_call_phase(
                text,
                call_in_step,
                encoder_embeds,
                cond_first=(adapter.kind == "flux"),
            )
            phase_call_counts.clear()
        else:
            call_phase = None
        if layers is not None:
            layers.set_step(
                timestep,
                noise,
                cfg_pair=cfg_pair,
                sequential_cfg=is_sequential,
                call_phase=call_phase,
            )

    def record(region, stream, value):
        active_mask = active_masks if (active_masks and stream in _TEXT_STREAMS) else None
        if layers is not None:
            layers.add(
                region.path,
                region.block,
                stream,
                value,
                conditioned=True,
                token_mask=active_mask,
            )
            return
        if not _matches(stream, filters.get("stream")):
            return
        if noise is None or not filters.get("noise_min", 0.0) <= noise <= filters.get(
            "noise_max", 1.0
        ):
            return
        if not isinstance(value, torch.Tensor) or value.ndim == 0 or value.numel() == 0:
            return
        if noise < 1 / 3:
            interval = "low [0,1/3)"
        elif noise < 2 / 3:
            interval = "middle [1/3,2/3)"
        else:
            interval = "high [2/3,1]"

        if is_sequential:
            region_key = (region.path, region.block, stream, interval)
            if call_phase is not None:
                role = call_phase
                phase_key = (*region_key, role)
                step_call_idx = phase_call_counts[phase_key]
                phase_call_counts[phase_key] = step_call_idx + 1
            else:
                count = seq_pair_counts[region_key]
                seq_pair_counts[region_key] = count + 1
                role = "uncond" if count % 2 == 0 else "cond"
                step_call_idx = count // 2
            buf_key = (step_index, *region_key, step_call_idx)
            if role == "uncond":
                existing = seq_buffer.get(buf_key)
                if existing is not None and existing["role"] == "cond":
                    seq_buffer.pop(buf_key)
                    _emit_region(
                        existing["region"],
                        existing["stream"],
                        existing["value"],
                        existing["interval"],
                        existing["noise"],
                        existing["timestep"],
                        token_mask=existing["token_mask"],
                        uncond_value=value.detach(),
                        cfg_pair_flag=False,
                    )
                else:
                    seq_buffer[buf_key] = {"role": "uncond", "value": value.detach().clone()}
                return
            existing = seq_buffer.pop(buf_key, None)
            if existing is not None and existing["role"] == "uncond":
                _emit_region(
                    region,
                    stream,
                    value,
                    interval,
                    noise,
                    timestep,
                    token_mask=active_mask,
                    uncond_value=existing["value"],
                    cfg_pair_flag=False,
                )
                return
            if call_phase == "cond":
                seq_buffer[buf_key] = {
                    "role": "cond",
                    "region": region,
                    "stream": stream,
                    "interval": interval,
                    "noise": noise,
                    "timestep": timestep,
                    "token_mask": active_mask,
                    "value": value.detach().clone(),
                }
                return

        paired = cfg_pair and value.ndim >= 2 and value.shape[0] == 2
        _emit_region(
            region,
            stream,
            value,
            interval,
            noise,
            timestep,
            token_mask=active_mask,
            uncond_value=None,
            cfg_pair_flag=paired,
        )

    def after_prediction(module, args, result):
        value = _first_float(result)
        if value is None or value.ndim not in (3, 4):
            return
        in_channels = getattr(getattr(module, "config", None), "in_channels", None)
        if (
            adapter.kind == "pixart-alpha"
            and value.ndim == 4
            and isinstance(in_channels, int)
            and value.shape[1] == 2 * in_channels
        ):
            value = value[:, :in_channels]
        record(Region(root, root, "model_prediction", module), "model_prediction", value)

    def after_region(region):
        def hook(module, args, result):
            value = _first_float(result)
            if value is not None:
                record(region, region.stream, value)

        return hook

    def after_content_region(region):
        def hook(module, args, result):
            if not active_masks:
                return
            value = _first_float(result)
            if value is not None:
                layers.add(
                    region.path,
                    region.block,
                    f"{region.stream}.content",
                    value,
                    conditioned=True,
                    token_mask=active_masks,
                )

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
        flagged = _parse_checker_flag(result)
        if flagged is not None and "safety_checker" in rows:
            rows["safety_checker"]["decision"] = "flag" if flagged else "pass"

    def on_tokenize(slot_idx, tok, args, kwargs, result):
        nonlocal extracting_mask
        if extracting_mask:
            return
        if not (
            (isinstance(result, Mapping) or hasattr(result, "get"))
            and "input_ids" in result
            and isinstance(result["input_ids"], torch.Tensor)
        ):
            return
        is_real_encode = (
            kwargs.get("max_length") is not None
            or kwargs.get("padding") == "max_length"
            or bool(kwargs.get("truncation"))
        )
        if not is_real_encode and slot_masks[slot_idx] is not None:
            return
        text = args[0] if args else kwargs.get("text")
        if isinstance(text, (list, tuple)) and len(text) == 1 and isinstance(text[0], str):
            text = text[0]
        cond_text = None
        if isinstance(text, str):
            if not text.strip():
                role = "uncond"
            elif (
                prompt is not None
                and text != prompt
                and _alpha_tokens(text) != _alpha_tokens(prompt)
                and "cond" in seen_tok_roles[slot_idx]
            ):
                role = "uncond"
            else:
                role = "cond"
                cond_text = text
            seen_tok_roles[slot_idx].add(role)
            slot_roles[slot_idx].append(role)
            tokenized_ids[slot_idx].append((result["input_ids"].detach().cpu(), role))
        elif isinstance(text, (list, tuple)) and len(text) == 2 and all(isinstance(x, str) for x in text):
            cond_text = text[1] if text[1].strip() else text[0]
        if cond_text is not None:
            seq_len = int(result["input_ids"].shape[-1])
            existing = slot_masks[slot_idx]
            if seq_len > 0 and (
                existing is None
                or existing.numel() != seq_len
                or (prompt is not None and cond_text != prompt)
            ):
                extracting_mask = True
                try:
                    slot_masks[slot_idx] = extract_content_mask(
                        [tok], cond_text, max_lengths=[seq_len]
                    )[0]
                    active_masks[:] = [m for m in slot_masks if m is not None]
                finally:
                    extracting_mask = False

    def on_text_encoder(slot_idx, enc_attr, args, kwargs, result):
        tensor = _first_float(result)
        in_ids = args[0] if args else kwargs.get("input_ids")
        role = None
        if isinstance(in_ids, torch.Tensor) and not in_ids.is_floating_point():
            cpu_ids = in_ids.detach().cpu()
            matches = {
                r
                for tid, r in tokenized_ids[slot_idx]
                if tid.shape == cpu_ids.shape and torch.equal(tid, cpu_ids)
            }
            if len(matches) == 1:
                role = next(iter(matches))
        if role is None and slot_roles[slot_idx]:
            role = slot_roles[slot_idx].popleft()
        elif role is not None and slot_roles[slot_idx]:
            try:
                slot_roles[slot_idx].remove(role)
            except ValueError:
                pass
        if tensor is not None and role in ("cond", "uncond") and tensor.ndim >= 2 and tensor.shape[0] == 1:
            encoder_embeds[role].append(tensor.detach())
        if layers is not None and tensor is not None and tensor.ndim == 3 and active_masks:
            slot_mask = (
                slot_masks[slot_idx]
                if slot_idx < len(slot_masks) and slot_masks[slot_idx] is not None
                else active_masks
            )
            if role == "cond" and tensor.shape[0] == 1:
                layers.add(
                    enc_attr,
                    enc_attr,
                    "text_conditioning.content",
                    tensor,
                    conditioned=False,
                    token_mask=slot_mask,
                )
            elif cfg_enabled and tensor.shape[0] == 2:
                layers.add(
                    enc_attr,
                    enc_attr,
                    "text_conditioning.content",
                    tensor[1:2],
                    conditioned=False,
                    token_mask=slot_mask,
                )

    def after_scheduler_step(args, kwargs, result):
        nonlocal step_index, step_call_count
        step_index += 1
        step_call_count = 0

    with ExitStack() as stack:

        def retain(handle):
            stack.callback(handle.remove)

        stack.enter_context(
            observe_pre_denoiser(
                pipe,
                stages,
                adapter=adapter,
                prompt=prompt,
                runtime_events=runtime_events,
                mark=mark,
                checker_state=checker_state,
            )
        )

        retain(denoiser.register_forward_pre_hook(start_step, with_kwargs=True))
        if _matches(root, filters.get("module")) and _matches(root, filters.get("block")):
            retain(denoiser.register_forward_hook(after_prediction))

        for idx, attr in enumerate(text_encoder_attrs):
            enc = getattr(pipe, attr, None)
            if isinstance(enc, torch.nn.Module):
                retain(enc.register_forward_pre_hook(stage_pre(attr)))
                retain(
                    enc.register_forward_hook(
                        lambda module, args, kwargs, result, i=idx, a=attr: on_text_encoder(
                            i, a, args, kwargs, result
                        ),
                        with_kwargs=True,
                    )
                )
            elif callable(enc):
                _wrap_callable_attr(
                    stack,
                    pipe,
                    attr,
                    lambda p=attr: mark(p),
                    returned=lambda args, kwargs, result, i=idx, a=attr: on_text_encoder(
                        i, a, args, kwargs, result
                    ),
                )

        for idx, attr in enumerate(tokenizer_attrs):
            tok = getattr(pipe, attr, None)
            if tok is None:
                continue
            for method in ("_call_one", "_encode_plus"):
                if callable(getattr(tok, method, None)):
                    _wrap_method(
                        stack,
                        tok,
                        method,
                        lambda p=attr: None if extracting_mask else mark(p),
                        returned=lambda args, kwargs, res, i=idx, t=tok: on_tokenize(i, t, args, kwargs, res),
                    )
                    break

        if callable(getattr(getattr(pipe, "scheduler", None), "step", None)):
            _wrap_method(
                stack,
                pipe.scheduler,
                "step",
                lambda: mark("scheduler.step"),
                returned=after_scheduler_step,
            )
        if callable(getattr(getattr(pipe, "vae", None), "decode", None)):
            _wrap_method(stack, pipe.vae, "decode", lambda: mark("vae.decode"))
        if callable(getattr(pipe, "check_inputs", None)):
            _wrap_method(stack, pipe, "check_inputs", lambda: mark("pipeline.check_inputs"))
        if rows.get("feature_extractor", {}).get("observability") == "observable":
            _wrap_method(
                stack, pipe.feature_extractor, "preprocess", lambda: mark("feature_extractor")
            )

        safety_checker = getattr(pipe, "safety_checker", None)
        if isinstance(safety_checker, torch.nn.Module):
            retain(safety_checker.register_forward_pre_hook(stage_pre("safety_checker")))
            retain(safety_checker.register_forward_hook(after_checker))
        elif callable(safety_checker):
            _wrap_callable_attr(
                stack,
                pipe,
                "safety_checker",
                lambda: mark("safety_checker"),
                returned=lambda args, kwargs, res: after_checker(safety_checker, args, res),
            )

        hooked_stage_paths = set()
        for region in specs:
            if region.path in rows and region.path not in hooked_stage_paths:
                hooked_stage_paths.add(region.path)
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
            elif (
                layers is not None
                and region.stream in _TEXT_STREAMS
                and _matches(f"{region.stream}.content", filters.get("stream"))
            ):
                retain(region.module.register_forward_hook(after_content_region(region)))

        try:
            yield
        finally:
            if layers is None:
                _flush_seq_buffer()
