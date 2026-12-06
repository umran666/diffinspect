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
from .layers import (
    _apply_token_mask,
    _channel_axis,
    _first_float,
    _interval,
    directional_features,
)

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


def _make_call_wrapper(fn, entered, returned=None, on_error=None):
    def invoke(*args, **kwargs):
        if entered is not None:
            entered()
        try:
            result = fn(*args, **kwargs)
        except BaseException as error:
            if on_error is not None:
                on_error(args, kwargs, error)
            raise
        if returned is not None:
            returned(args, kwargs, result)
        return result

    return invoke


def _install_scoped_attr(stack, target, name, value):
    had_instance_value = name in vars(target)
    previous = vars(target).get(name)
    setattr(target, name, value)
    if had_instance_value:
        stack.callback(setattr, target, name, previous)
    else:
        stack.callback(delattr, target, name)


def _wrap_method(stack, target, name, entered, returned=None, on_error=None):
    """Shadow a bound method on just this instance for the duration of the trace."""
    original = getattr(target, name)
    wrapper = wraps(original)(_make_call_wrapper(original, entered, returned, on_error))
    _install_scoped_attr(stack, target, name, wrapper)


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
    proxy = _CallableProxy(comp, _make_call_wrapper(comp, entered, returned, on_error))
    _install_scoped_attr(stack, owner, attr, proxy)


def _decode_rewriter_texts(pipe, args, kwargs, result, fallback_prompt):
    direct_out = _as_text_list(result)
    if direct_out is not None:
        raw_in = args[0] if args else kwargs.get("prompt", kwargs.get("text"))
        before = _as_text_list(raw_in) or (
            [fallback_prompt] if isinstance(fallback_prompt, str) else None
        )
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
    if isinstance(input_ids, torch.Tensor) and not input_ids.is_floating_point():
        before = tok.batch_decode(input_ids.detach().cpu(), skip_special_tokens=True)
    elif isinstance(fallback_prompt, str):
        before = [fallback_prompt] * len(after)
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
        serializable_after = raw_after if _as_text_list(raw_after) is not None else after
        if before != after:
            row.setdefault("changes", []).append({"before": before, "after": serializable_after})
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
                checker_state["failed"] = False
                record_mark("input_checker")

            def return_checker(args, kwargs, result):
                nonlocal depth
                depth = max(0, depth - 1)
                checker_state["in_checker"] = depth > 0
                flagged = _parse_checker_flag(result)
                row = rows.get("input_checker")
                if row is not None and flagged is not None:
                    if flagged or row.get("decision") is None:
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


class _PromptTokenState:
    """Track prompt content token masks and cond/uncond encoder embeddings per slot."""

    def __init__(self, pipe, adapter: PipelineAdapter, prompt: str | None, layers, cfg_enabled: bool):
        self.prompt = prompt
        self.layers = layers
        self.cfg_enabled = cfg_enabled
        self.tokenizer_attrs = adapter.tokenizer_attrs or ("tokenizer",)
        self.text_encoder_attrs = adapter.text_encoder_attrs or ("text_encoder",)
        self.tokenizers = [getattr(pipe, attr, None) for attr in self.tokenizer_attrs]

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
            for tok in self.tokenizers
        ]
        callable_toks = [tok if callable(tok) else None for tok in self.tokenizers]
        self.slot_masks: list[torch.Tensor | None] = [None] * len(self.tokenizers)
        if prompt is not None and any(tok is not None for tok in callable_toks):
            extracted = iter(
                extract_content_mask(callable_toks, prompt, max_lengths=inferred_max_lengths)
            )
            for idx, tok in enumerate(callable_toks):
                if tok is not None:
                    self.slot_masks[idx] = next(extracted, None)
        self.active_masks: list[torch.Tensor] = [m for m in self.slot_masks if m is not None]
        self.slot_roles: dict[int, deque[str]] = defaultdict(deque)
        self.tokenized_ids: dict[int, list[tuple[torch.Tensor, str]]] = defaultdict(list)
        self.seen_tok_roles: dict[int, set[str]] = defaultdict(set)
        self.encoder_embeds: dict[str, list[torch.Tensor]] = {"cond": [], "uncond": []}
        self.extracting_mask = False

    def mask_for(self, stream: str) -> list[torch.Tensor] | None:
        return self.active_masks if (self.active_masks and stream in _TEXT_STREAMS) else None

    def on_tokenize(self, slot_idx: int, tok, args, kwargs, result) -> None:
        if self.extracting_mask:
            return
        if not (
            (isinstance(result, Mapping) or hasattr(result, "get"))
            and "input_ids" in result
            and isinstance(result["input_ids"], torch.Tensor)
        ):
            return
        text = args[0] if args else kwargs.get("text")
        if isinstance(text, (list, tuple)) and len(text) == 1 and isinstance(text[0], str):
            text = text[0]

        is_truncation_probe = (
            isinstance(text, str)
            and "cond" in self.seen_tok_roles[slot_idx]
            and kwargs.get("max_length") is None
            and kwargs.get("padding") in (None, False, "longest", "do_not_pad")
            and not kwargs.get("truncation")
        )
        cond_text = None
        if isinstance(text, str):
            if not text.strip():
                role = "uncond"
            elif (
                self.prompt is not None
                and text != self.prompt
                and _alpha_tokens(text) != _alpha_tokens(self.prompt)
                and "cond" in self.seen_tok_roles[slot_idx]
            ):
                role = "uncond"
            else:
                if is_truncation_probe:
                    return
                role = "cond"
                cond_text = text
            self.seen_tok_roles[slot_idx].add(role)
            self.slot_roles[slot_idx].append(role)
            self.tokenized_ids[slot_idx].append((result["input_ids"].detach().cpu(), role))
        elif isinstance(text, (list, tuple)) and len(text) == 2 and all(isinstance(x, str) for x in text):
            cond_text = text[1] if text[1].strip() else text[0]
            if cond_text.strip():
                self.seen_tok_roles[slot_idx].add("cond")

        existing = self.slot_masks[slot_idx]
        if cond_text is not None:
            seq_len = int(result["input_ids"].shape[-1])
            if seq_len > 0 and (
                existing is None
                or existing.numel() != seq_len
                or (self.prompt is not None and cond_text != self.prompt)
            ):
                self.extracting_mask = True
                try:
                    self.slot_masks[slot_idx] = extract_content_mask(
                        [tok], cond_text, max_lengths=[seq_len]
                    )[0]
                    self.active_masks[:] = [m for m in self.slot_masks if m is not None]
                finally:
                    self.extracting_mask = False

    def on_text_encoder(self, slot_idx: int, enc_attr: str, args, kwargs, result) -> None:
        tensor = _first_float(result)
        in_ids = args[0] if args else kwargs.get("input_ids")
        role = None
        if isinstance(in_ids, torch.Tensor) and not in_ids.is_floating_point():
            cpu_ids = in_ids.detach().cpu()
            matches = {
                r
                for tid, r in self.tokenized_ids[slot_idx]
                if tid.shape == cpu_ids.shape and torch.equal(tid, cpu_ids)
            }
            if len(matches) == 1:
                role = next(iter(matches))
        if role is None and self.slot_roles[slot_idx]:
            role = self.slot_roles[slot_idx].popleft()
        elif role is not None and self.slot_roles[slot_idx]:
            try:
                self.slot_roles[slot_idx].remove(role)
            except ValueError:
                pass
        if tensor is not None and role in ("cond", "uncond") and tensor.ndim >= 2 and tensor.shape[0] == 1:
            self.encoder_embeds[role].append(tensor.detach())
        if self.layers is not None and tensor is not None and tensor.ndim == 3 and self.active_masks:
            slot_mask = (
                self.slot_masks[slot_idx]
                if slot_idx < len(self.slot_masks) and self.slot_masks[slot_idx] is not None
                else self.active_masks
            )
            if role == "cond" and tensor.shape[0] == 1:
                self.layers.add(
                    enc_attr,
                    enc_attr,
                    "text_conditioning.content",
                    tensor,
                    conditioned=False,
                    token_mask=slot_mask,
                )
            elif self.cfg_enabled and tensor.shape[0] == 2:
                self.layers.add(
                    enc_attr,
                    enc_attr,
                    "text_conditioning.content",
                    tensor[1:2],
                    conditioned=False,
                    token_mask=slot_mask,
                )

    def infer_call_phase(self, text, call_in_step: int, *, cond_first: bool) -> str:
        if isinstance(text, torch.Tensor):
            cond_match = any(
                t.shape == text.shape and t.device == text.device and torch.equal(t, text.detach())
                for t in self.encoder_embeds["cond"]
            )
            uncond_match = any(
                t.shape == text.shape and t.device == text.device and torch.equal(t, text.detach())
                for t in self.encoder_embeds["uncond"]
            )
            if cond_match and not uncond_match:
                return "cond"
            if uncond_match and not cond_match:
                return "uncond"
        if cond_first:
            return "cond" if call_in_step % 2 == 0 else "uncond"
        return "uncond" if call_in_step % 2 == 0 else "cond"


class _RegionRecorder:
    """Buffer and emit standalone region summaries, including sequential CFG pairs."""

    def __init__(self, regions: list[dict], filters: dict, layers):
        self.regions = regions
        self.filters = filters
        self.layers = layers
        self.last_seq_step: int | None = None
        self.seq_buffer: dict = {}
        self.seq_pair_counts: dict = defaultdict(int)
        self.phase_call_counts: dict = defaultdict(int)

    def begin_step(self, step_index: int, is_sequential: bool) -> None:
        if not is_sequential:
            return
        if self.last_seq_step is not None and step_index != self.last_seq_step:
            self.flush_seq_buffer()
            self.seq_pair_counts.clear()
        self.last_seq_step = step_index
        self.phase_call_counts.clear()

    def emit_region(
        self,
        region: Region,
        stream: str,
        value: torch.Tensor,
        interval: str,
        noise_val: float,
        timestep_val: float,
        *,
        token_mask=None,
        uncond_value=None,
        cfg_pair_flag: bool = False,
    ) -> None:
        conditional = value[1:2] if cfg_pair_flag else value
        target = conditional
        if token_mask is not None:
            target, _ = _apply_token_mask(conditional, _channel_axis(conditional, None), token_mask)
        mean, rms = _summary(target)
        self.regions.append(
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

    def _emit_buffered(self, entry: dict, uncond_value=None) -> None:
        self.emit_region(
            entry["region"],
            entry["stream"],
            entry["value"],
            entry["interval"],
            entry["noise"],
            entry["timestep"],
            token_mask=entry["token_mask"],
            uncond_value=uncond_value,
            cfg_pair_flag=False,
        )

    def flush_seq_buffer(self) -> None:
        for entry in self.seq_buffer.values():
            if entry["role"] == "cond":
                self._emit_buffered(entry)
        self.seq_buffer.clear()

    def record(
        self,
        region: Region,
        stream: str,
        value: torch.Tensor,
        *,
        step_index: int,
        timestep: float | None,
        noise: float | None,
        cfg_pair: bool,
        is_sequential: bool,
        call_phase: str | None,
        token_mask,
    ) -> None:
        if self.layers is not None:
            self.layers.add(
                region.path,
                region.block,
                stream,
                value,
                conditioned=True,
                token_mask=token_mask,
            )
            return
        if not _matches(stream, self.filters.get("stream")):
            return
        if noise is None or not self.filters.get("noise_min", 0.0) <= noise <= self.filters.get(
            "noise_max", 1.0
        ):
            return
        if not isinstance(value, torch.Tensor) or value.ndim == 0 or value.numel() == 0:
            return
        interval = _interval(noise)
        uncond_value = None
        if is_sequential:
            region_key = (region.path, region.block, stream, interval)
            if call_phase is not None:
                role = call_phase
                phase_key = (*region_key, role)
                step_call_idx = self.phase_call_counts[phase_key]
                self.phase_call_counts[phase_key] = step_call_idx + 1
            else:
                count = self.seq_pair_counts[region_key]
                self.seq_pair_counts[region_key] = count + 1
                role = "uncond" if count % 2 == 0 else "cond"
                step_call_idx = count // 2
            buf_key = (step_index, *region_key, step_call_idx)
            if role == "uncond":
                existing = self.seq_buffer.get(buf_key)
                if existing is not None and existing["role"] == "cond":
                    self.seq_buffer.pop(buf_key)
                    self._emit_buffered(existing, uncond_value=value.detach())
                else:
                    self.seq_buffer[buf_key] = {"role": "uncond", "value": value.detach().clone()}
                return
            existing = self.seq_buffer.pop(buf_key, None)
            if existing is not None and existing["role"] == "uncond":
                uncond_value = existing["value"]
            elif call_phase == "cond":
                self.seq_buffer[buf_key] = {
                    "role": "cond",
                    "region": region,
                    "stream": stream,
                    "interval": interval,
                    "noise": noise,
                    "timestep": timestep,
                    "token_mask": token_mask,
                    "value": value.detach().clone(),
                }
                return

        paired = cfg_pair and uncond_value is None and value.ndim >= 2 and value.shape[0] == 2
        self.emit_region(
            region,
            stream,
            value,
            interval,
            noise,
            timestep,
            token_mask=token_mask,
            uncond_value=uncond_value,
            cfg_pair_flag=paired,
        )


def _register_pipeline_hooks(
    stack: ExitStack,
    pipe,
    adapter: PipelineAdapter,
    specs: list[Region],
    rows: dict,
    filters: dict,
    layers,
    mark,
    token_state: _PromptTokenState,
    callbacks: dict,
) -> None:
    """Attach scoped hooks and method wrappers for encoders, tokenizers, stages, and regions."""
    retain = lambda handle: stack.callback(handle.remove)
    root = adapter.denoiser_attr
    denoiser = getattr(pipe, root)

    retain(denoiser.register_forward_pre_hook(callbacks["start_step"], with_kwargs=True))
    if _matches(root, filters.get("module")) and _matches(root, filters.get("block")):
        retain(denoiser.register_forward_hook(callbacks["after_prediction"]))

    for idx, attr in enumerate(token_state.text_encoder_attrs):
        enc = getattr(pipe, attr, None)
        if isinstance(enc, torch.nn.Module):
            retain(enc.register_forward_pre_hook(lambda m, a, p=attr: mark(p)))
            retain(
                enc.register_forward_hook(
                    lambda m, a, kw, res, i=idx, p=attr: token_state.on_text_encoder(i, p, a, kw, res),
                    with_kwargs=True,
                )
            )
        elif callable(enc):
            _wrap_callable_attr(
                stack,
                pipe,
                attr,
                lambda p=attr: mark(p),
                returned=lambda a, kw, res, i=idx, p=attr: token_state.on_text_encoder(i, p, a, kw, res),
            )

    for idx, attr in enumerate(token_state.tokenizer_attrs):
        tok = getattr(pipe, attr, None)
        for method in ("_call_one", "_encode_plus"):
            if tok is not None and callable(getattr(tok, method, None)):
                _wrap_method(
                    stack,
                    tok,
                    method,
                    lambda p=attr: None if token_state.extracting_mask else mark(p),
                    returned=lambda a, kw, res, i=idx, t=tok: token_state.on_tokenize(i, t, a, kw, res),
                )
                break

    if callable(getattr(getattr(pipe, "scheduler", None), "step", None)):
        _wrap_method(
            stack,
            pipe.scheduler,
            "step",
            lambda: mark("scheduler.step"),
            returned=callbacks["after_scheduler_step"],
        )
    if callable(getattr(getattr(pipe, "vae", None), "decode", None)):
        _wrap_method(stack, pipe.vae, "decode", lambda: mark("vae.decode"))
    if callable(getattr(pipe, "check_inputs", None)):
        _wrap_method(stack, pipe, "check_inputs", lambda: mark("pipeline.check_inputs"))
    if rows.get("feature_extractor", {}).get("observability") == "observable":
        _wrap_method(stack, pipe.feature_extractor, "preprocess", lambda: mark("feature_extractor"))

    safety_checker = getattr(pipe, "safety_checker", None)
    if isinstance(safety_checker, torch.nn.Module):
        retain(safety_checker.register_forward_pre_hook(lambda m, a: mark("safety_checker")))
        retain(safety_checker.register_forward_hook(callbacks["after_checker"]))
    elif callable(safety_checker):
        _wrap_callable_attr(
            stack,
            pipe,
            "safety_checker",
            lambda: mark("safety_checker"),
            returned=lambda a, kw, res: callbacks["after_checker"](safety_checker, a, res),
        )

    hooked_stage_paths = set()
    for region in specs:
        if region.path in rows and region.path not in hooked_stage_paths:
            hooked_stage_paths.add(region.path)
            retain(region.module.register_forward_pre_hook(lambda m, a, p=region.path: mark(p)))
        if not _matches(region.path, filters.get("module")) or not _matches(region.block, filters.get("block")):
            continue
        if region.skip_inputs:
            retain(region.module.register_forward_pre_hook(callbacks["before_skip"](region), with_kwargs=True))
        elif layers is None and _matches(region.stream, filters.get("stream")):
            retain(region.module.register_forward_hook(callbacks["after_region"](region)))
        elif layers is not None and region.stream in _TEXT_STREAMS and _matches(f"{region.stream}.content", filters.get("stream")):
            retain(region.module.register_forward_hook(callbacks["after_content_region"](region)))


def _build_step_callbacks(
    pipe,
    adapter: PipelineAdapter,
    rows: dict,
    layers,
    mark,
    token_state: _PromptTokenState,
    recorder: _RegionRecorder,
    *,
    cfg_enabled: bool,
    sequential_cfg: bool,
    num_steps: int | None,
    checker_state: dict,
) -> dict:
    """Create the denoiser, region, checker, and scheduler hooks for one capture pass."""
    root = adapter.denoiser_attr
    step_state = {
        "step_index": 0,
        "step_call_count": 0,
        "timestep": None,
        "noise": None,
        "cfg_pair": False,
        "is_sequential": False,
        "call_phase": None,
    }

    def record(region, stream, value):
        recorder.record(
            region,
            stream,
            value,
            step_index=step_state["step_index"],
            timestep=step_state["timestep"],
            noise=step_state["noise"],
            cfg_pair=step_state["cfg_pair"],
            is_sequential=step_state["is_sequential"],
            call_phase=step_state["call_phase"],
            token_mask=token_state.mask_for(stream),
        )

    def start_step(module, args, kwargs):
        mark(root)
        checker_state["failed"] = False
        t = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        idx = step_state["step_index"]
        timestep = float(idx) if t is None else float(t.reshape(-1)[0].item() if isinstance(t, torch.Tensor) else t)
        scheduler = getattr(pipe, "scheduler", None)
        timesteps = getattr(scheduler, "timesteps", None)
        total_steps = num_steps if num_steps is not None else ((len(timesteps) if timesteps is not None else 1) or 1)
        noise, _ = noise_coordinate(scheduler, timestep, idx, total_steps)
        latents = kwargs.get(adapter.latent_arg, args[0] if args else None)
        text = kwargs.get(
            "encoder_hidden_states",
            kwargs.get("context", kwargs.get("caption", args[2] if len(args) > 2 else None)),
        )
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
        call_in_step = step_state["step_call_count"]
        step_state["step_call_count"] = call_in_step + 1
        call_phase = None
        if is_sequential:
            recorder.begin_step(idx, True)
            call_phase = token_state.infer_call_phase(
                text, call_in_step, cond_first=(adapter.kind == "flux")
            )
        step_state.update(
            timestep=timestep,
            noise=noise,
            cfg_pair=cfg_pair,
            is_sequential=is_sequential,
            call_phase=call_phase,
        )
        if layers is not None:
            layers.set_step(
                timestep,
                noise,
                cfg_pair=cfg_pair,
                sequential_cfg=is_sequential,
                call_phase=call_phase,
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

    def after_checker(module, args, result):
        flagged = _parse_checker_flag(result)
        if flagged is not None and "safety_checker" in rows:
            rows["safety_checker"]["decision"] = "flag" if flagged else "pass"

    def after_region(region):
        def hook(module, args, result):
            value = _first_float(result)
            if value is not None:
                record(region, region.stream, value)

        return hook

    def after_content_region(region):
        def hook(module, args, result):
            value = _first_float(result)
            if value is not None and value.ndim == 3 and token_state.active_masks:
                layers.add(
                    region.path,
                    region.block,
                    f"{region.stream}.content",
                    value,
                    conditioned=True,
                    token_mask=token_state.active_masks,
                )

        return hook

    def before_skip(region):
        def hook(module, args, kwargs):
            states = kwargs.get("res_hidden_states_tuple", args[1] if len(args) > 1 else ())
            for idx, res in enumerate(states):
                record(region, f"skip_input.{idx}", res)

        return hook

    return {
        "start_step": start_step,
        "after_prediction": after_prediction,
        "after_region": after_region,
        "after_content_region": after_content_region,
        "before_skip": before_skip,
        "after_checker": after_checker,
        "after_scheduler_step": lambda a, kw, res: step_state.update(
            step_index=step_state["step_index"] + 1, step_call_count=0
        ),
    }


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

    if checker_state is None:
        checker_state = {"in_checker": False, "failed": False}
    token_state = _PromptTokenState(pipe, adapter, prompt, layers, cfg_enabled)
    recorder = _RegionRecorder(regions, filters, layers)
    callbacks = _build_step_callbacks(
        pipe,
        adapter,
        rows,
        layers,
        mark,
        token_state,
        recorder,
        cfg_enabled=cfg_enabled,
        sequential_cfg=sequential_cfg,
        num_steps=num_steps,
        checker_state=checker_state,
    )

    with ExitStack() as stack:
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
        _register_pipeline_hooks(
            stack, pipe, adapter, specs, rows, filters, layers, mark, token_state, callbacks
        )
        try:
            yield
        finally:
            if layers is None:
                recorder.flush_seq_buffer()
