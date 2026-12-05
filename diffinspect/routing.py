"""Read returned attention probabilities and declared router outputs during layer inspection."""

from __future__ import annotations

import math
from contextlib import ExitStack, contextmanager

import torch

from .capture import _wrap_method
from .layers import _output_leaves

_HEAD_ROWS, _QUERIES, _KEYS = 16, 64, 128
_RETURNS = 128
_ROUTER_VALUES = 64
_EXPERT_IDS = {"expert_ids", "expert_indices", "selected_experts"}
_GATE_VALUES = {"router_probs", "router_probabilities", "routing_weights", "router_logits"}


def _finite_values(tensor):
    return [x if math.isfinite(x) else None for x in tensor.detach().tolist()]


def _attention_mass(probs, paired, heads):
    rows, queries, keys = probs.shape
    branches = {"returned_rows": probs}
    if paired and rows == 2 * heads:
        branches = {"unconditioned": probs[:heads], "conditioned": probs[heads:]}
    rows_per_branch = rows // len(branches)
    h, q, k = (
        math.ceil(size / limit)
        for size, limit in ((rows_per_branch, _HEAD_ROWS), (queries, _QUERIES), (keys, _KEYS))
    )
    return {
        "shape": list(probs.shape),
        "head_row_stride": h,
        "query_stride": q,
        "key_positions": list(range(0, keys, k)),
        "sampled": any(stride > 1 for stride in (h, q, k)),
        "mean_key_mass": {
            name: _finite_values(branch[::h, ::q, ::k].mean(dim=(0, 1), dtype=torch.float32))
            for name, branch in branches.items()
        },
    }


def _router_fields(output):
    fields, omissions = [], {}
    for path, value in _output_leaves(output, omissions):
        key = path.rsplit("/", 1)[-1]
        if not key.startswith(("key:", "field:")) or not isinstance(value, torch.Tensor):
            continue
        name = key.split(":", 1)[1]
        if (
            name not in _EXPERT_IDS | _GATE_VALUES
            or value.is_nested
            or value.device.type == "meta"
            or value.layout != torch.strided
            or not value.numel()
        ):
            continue
        if name in _EXPERT_IDS and (
            value.is_floating_point() or value.is_complex() or value.dtype == torch.bool
        ):
            continue
        if name in _GATE_VALUES and not value.is_floating_point():
            continue
        # Keep the original multidimensional coordinates, including the expert axis.
        strides = [1] * value.ndim
        sizes = list(value.shape)
        while math.prod(sizes) > _ROUTER_VALUES:
            axis = max(range(len(sizes)), key=sizes.__getitem__)
            strides[axis] *= 2
            sizes[axis] = math.ceil(value.shape[axis] / strides[axis])
        sample = value.detach()[tuple(slice(None, None, stride) for stride in strides)].reshape(-1)
        fields.append(
            {
                "output_path": path,
                "field": name,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "strides": strides,
                "values": _finite_values(sample),
            }
        )
    return fields, omissions


def _block(name):
    parts = name.split(".")
    return parts[0] if len(parts) == 1 or parts[0] == "mid_block" else ".".join(parts[:2])


def _row(path):
    return {
        "path": path,
        "forward_calls": 0,
        "observations": [],
        "filtered_returns": 0,
        "omitted_returns": 0,
        "unsupported_returns": 0,
    }


@contextmanager
def observe_routing(layers, runtime):
    from diffusers.models.attention_processor import (
        Attention,
        AttnProcessor,
        SlicedAttnProcessor,
    )

    attention, routers = [], []
    registered_routers = {}
    runtime["routing"] = {
        "attention": attention,
        "routers": routers,
        "router_status": "no_declared_router_found",
        "attention_scope": "Denoiser Diffusers cross-attention and joint-attention modules.",
        "router_scope": "Registered pipeline components with a named router or gate and a declared expert collection or count.",
        "attention_method": "Arithmetic mean of returned post-softmax probabilities over the indicated head rows and queries. Key positions index the returned matrix. Selected keys keep their original mass. No retokenization or probability reconstruction.",
        "limits": {
            "head_rows_per_branch": _HEAD_ROWS,
            "queries": _QUERIES,
            "keys": _KEYS,
            "returns_per_module": _RETURNS,
            "values_per_router_field": _ROUTER_VALUES,
        },
    }

    def selected(row, block, stream):
        if not layers._selected(row["path"], block, stream):
            row["filtered_returns"] += 1
            return False
        if len(row["observations"]) >= _RETURNS:
            row["omitted_returns"] += 1
            return False
        return True

    def timing(path):
        timed = layers.by_path[path]["component"] == layers.denoiser
        return {
            "timestep": layers.timestep if timed else None,
            "noise_level": layers.noise if timed else None,
        }

    with ExitStack() as stack:
        for module, registered in layers.objects.items():
            path = registered["path"]
            block = _block(path.partition(".")[2])
            joint = getattr(module, "added_kv_proj_dim", None) is not None
            flux = type(module).__name__ == "FluxAttention" and type(module).__module__.startswith(
                "diffusers."
            )
            if registered["component"] == layers.denoiser and (
                flux or isinstance(module, Attention) and (module.is_cross_attention or joint)
            ):
                processor = module.processor
                row = {**_row(path), "processor": type(processor).__qualname__, "score_returns": 0}
                attention.append(row)
                context = {}

                def entered(_module, args, kwargs, *, row=row, context=context):
                    row["forward_calls"] += 1
                    encoder = kwargs.get(
                        "encoder_hidden_states", args[1] if len(args) > 1 else None
                    )
                    context["shape"] = (
                        tuple(encoder.shape) if isinstance(encoder, torch.Tensor) else ()
                    )

                stack.callback(module.register_forward_pre_hook(entered, with_kwargs=True).remove)
                if not callable(getattr(module, "get_attention_scores", None)):
                    continue

                def scores(
                    _receipt,
                    result,
                    *,
                    row=row,
                    context=context,
                    block=block,
                    processor=processor,
                    module=module,
                    joint=joint,
                ):
                    row["score_returns"] += 1
                    if not selected(row, block, "attention_key_mass"):
                        return
                    if not (
                        isinstance(result, torch.Tensor)
                        and not result.is_nested
                        and result.device.type != "meta"
                        and result.ndim == 3
                        and result.numel()
                        and result.is_floating_point()
                        and result.layout == torch.strided
                    ):
                        row["unsupported_returns"] += 1
                        return
                    encoder = context.get("shape", ())
                    text = (
                        not joint
                        and type(processor) in (AttnProcessor, SlicedAttnProcessor)
                        and len(encoder) == 3
                        and encoder[1] == result.shape[-1]
                    )
                    paired = (
                        text
                        and type(processor) is AttnProcessor
                        and layers.cfg_pair
                        and encoder[0] == 2
                        and result.shape[0] == 2 * module.heads
                    )
                    row["observations"].append(
                        {
                            **timing(row["path"]),
                            "forward_call": row["forward_calls"],
                            "score_return": row["score_returns"],
                            "key_stream": "encoder_context_positions"
                            if text
                            else "processor_key_positions",
                            "cfg_scope": (
                                "separate_packed_branches"
                                if paired
                                else "unresolved_head_rows"
                                if layers.cfg_pair
                                else "no_verified_packed_pair"
                            ),
                            **_attention_mass(result, paired, module.heads),
                        }
                    )

                _wrap_method(
                    stack, module, "get_attention_scores", lambda _args, _kwargs: None, scores
                )

            # Require both a declared expert collection/count and its registered router.
            if not (
                isinstance(getattr(module, "experts", None), torch.nn.Module)
                or isinstance(getattr(module, "num_experts", None), int)
                and module.num_experts > 1
            ):
                continue
            for child_name, child in module.named_children():
                if child_name not in ("router", "gate"):
                    continue
                router_path = f"{path}.{child_name}"
                if child in registered_routers:
                    registered_routers[child]["declared_paths"].append(router_path)
                    continue
                row = {
                    **_row(layers.objects[child]["path"]),
                    "completed_returns": 0,
                    "declared_paths": [router_path],
                }
                routers.append(row)
                registered_routers[child] = row

                def router_entered(_module, _args, *, row=row):
                    row["forward_calls"] += 1

                def routed(_module, _args, output, *, row=row, block=block):
                    row["completed_returns"] += 1
                    if not selected(row, block, "router_outputs"):
                        return
                    fields, omissions = _router_fields(output)
                    if fields or omissions:
                        row["observations"].append(
                            {
                                **timing(row["path"]),
                                "forward_call": row["forward_calls"],
                                "fields": fields,
                                "output_omissions": omissions,
                            }
                        )
                    if not fields:
                        row["unsupported_returns"] += 1

                stack.callback(child.register_forward_pre_hook(router_entered).remove)
                stack.callback(child.register_forward_hook(routed).remove)
        try:
            yield
        finally:
            for row in attention:
                row["status"] = (
                    "observed"
                    if row["observations"]
                    else "filtered"
                    if row["filtered_returns"]
                    else "unsupported_return"
                    if row["unsupported_returns"]
                    else "probabilities_unobservable"
                    if row["forward_calls"]
                    else "not_called"
                )
            if routers:
                runtime["routing"]["router_status"] = "declared_routers"
            for row in routers:
                row["status"] = (
                    "observed"
                    if any(o["fields"] for o in row["observations"])
                    else "filtered"
                    if row["filtered_returns"]
                    else "router_fields_unobservable"
                    if row["completed_returns"]
                    else "no_completed_return"
                    if row["forward_calls"]
                    else "not_called"
                )
