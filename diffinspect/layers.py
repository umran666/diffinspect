"""Forward-call coverage for registered modules and bounded on-device activation samples."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import fields, is_dataclass
from fnmatch import fnmatchcase

import numpy as np
import torch
from torch import nn

from .full_statistics import float_statistics, integer_extrema

SAMPLE_LIMIT = 256
TRANSFER_BATCH = 128
DIRECTION_WIDTH = 16
_CHANNEL_SAMPLES = 64
_POSITION_SAMPLES = 16
_OUTPUT_LEAVES = 32
_OUTPUT_DEPTH = 8
_OUTPUT_NODES = 128
_OUTPUT_SCHEMAS = 64
_KEY_LENGTH = 128
_INTEGER_DTYPES = {
    getattr(torch, name) for name in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
    if hasattr(torch, name)
}


def _channel_vector(tensor, axis):
    """Average a deterministic spatial/token grid, then pool channel groups to at most 16."""
    view = tensor.detach().reshape(1) if tensor.ndim == 0 else tensor.detach().movedim(axis, 0)
    steps = [1] * (view.ndim - 1)
    sizes = list(view.shape[1:])
    while math.prod(sizes) > _POSITION_SAMPLES:
        i = max(range(len(sizes)), key=sizes.__getitem__)
        steps[i] *= 2
        sizes[i] = (view.shape[i + 1] + steps[i] - 1) // steps[i]
    channel_stride = (view.shape[0] + _CHANNEL_SAMPLES - 1) // _CHANNEL_SAMPLES
    sampled = view[(slice(None, None, channel_stride), *(slice(None, None, s) for s in steps))]
    # Conversion and reduction operate on <= 64 channels x 16 positions.
    channel_means = sampled.float().reshape(sampled.shape[0], -1).mean(dim=1)
    if channel_means.numel() > DIRECTION_WIDTH:
        return nn.functional.adaptive_avg_pool1d(channel_means[None, :], DIRECTION_WIDTH)[0]
    return channel_means


def _directional_tensors(value, cfg_pair=False, channel_axis=None):
    # NCHW/NCDHW for images; BF/BTD for feature and token sequences. The fixture's
    # unbatched 1-D output is a feature vector. Preserve the chosen axis and shape in JSON.
    axis = channel_axis if channel_axis is not None else (1 if value.ndim in (4, 5) else max(0, value.ndim - 1))
    target = value[1:2] if cfg_pair else value
    vector = _channel_vector(target, axis)
    delta = vector - _channel_vector(value[:1], axis) if cfg_pair else None
    scope = "cfg_conditioned" if cfg_pair else "whole_output"
    shape = "x".join(map(str, target.shape)) or "scalar"
    layout = f"channel_grid_v1/{scope}/{shape}/axis={axis}/width={vector.numel()}"
    return target, layout, vector, delta


def directional_features(value, *, cfg_pair=False, channel_axis=None):
    """Summarize one observed tensor; cfg_pair requires a verified unconditional/conditional batch."""
    _, layout, vector, delta = _directional_tensors(value, cfg_pair, channel_axis)
    features = {"directional_layout": layout}
    for key, tensor in (("directional", vector), ("cfg_delta", delta)):
        if tensor is not None:
            values = tensor.tolist()
            features[key] = values if all(map(math.isfinite, values)) else None
    return features


_BATCH_PRESERVING = (
    nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear, nn.GroupNorm, nn.LayerNorm,
    nn.SiLU, nn.GELU, nn.ReLU, nn.Dropout, nn.Identity, nn.Sequential,
)


def _has_batch_contract(path, module, args, kwargs):
    # Only the denoiser calls this test. A leading dimension of two alone can
    # represent positions, frequencies or a shared embedding lookup.
    relative = path.partition(".")[2]
    if not relative:
        return True
    if not relative.startswith(("down_blocks.", "up_blocks.", "mid_block.", "transformer_blocks.",
                                "conv_in", "conv_out", "conv_norm_out", "conv_act", "proj_in", "proj_out")):
        return False
    if not isinstance(module, _BATCH_PRESERVING):
        return False
    first = args[0] if args else kwargs.get("hidden_states", kwargs.get("input"))
    return isinstance(first, torch.Tensor) and first.ndim >= 2 and first.shape[0] == 2


def _count(mapping, key):
    mapping[key] = mapping.get(key, 0) + 1


def _output_leaves(output, omissions):
    """Walk structured returns without retaining tensor storage or recursing into cycles."""
    if isinstance(output, torch.Tensor):
        yield "", output
        return
    ancestors = set()
    nodes = leaves = 0
    stopped = False

    def walk(path, value, depth):
        nonlocal leaves, nodes, stopped
        nodes += 1
        if isinstance(value, Mapping):
            children = value.items()
            segment = "key:"
        elif isinstance(value, (tuple, list)):
            children = enumerate(value)
            segment = "index:"
        elif is_dataclass(value) and not isinstance(value, type):
            children = ((field.name, getattr(value, field.name)) for field in fields(value))
            segment = "field:"
        else:
            leaves += 1
            yield path, value
            return
        if id(value) in ancestors:
            _count(omissions, "cycle")
            return
        if depth >= _OUTPUT_DEPTH:
            _count(omissions, "depth_limit")
            return
        ancestors.add(id(value))
        try:
            for key, child in children:
                if leaves >= _OUTPUT_LEAVES or nodes >= _OUTPUT_NODES:
                    _count(omissions, "leaf_limit" if leaves >= _OUTPUT_LEAVES else "node_limit")
                    stopped = True
                    break
                if isinstance(key, str) and len(key) <= _KEY_LENGTH:
                    token = segment + key.replace("~", "~0").replace("/", "~1")
                elif type(key) is int and key.bit_length() <= 64:
                    token = ("int_key:" if segment == "key:" else segment) + str(key)
                else:
                    nodes += 1
                    _count(omissions, "unsupported_key")
                    continue
                yield from walk(path + "/" + token, child, depth + 1)
                if stopped:
                    break
        finally:
            ancestors.remove(id(value))

    yield from walk("", output, 0)


def _leaf_type(value):
    if isinstance(value, torch.Tensor):
        dtype = str(value.dtype)
        if value.layout != torch.strided or value.is_nested:
            return "tensor", dtype, "unsupported_layout"
        if value.device.type == "meta":
            return "tensor", dtype, "meta_tensor"
        if not value.numel():
            return "tensor", dtype, "empty_tensor"
        if value.is_floating_point():
            return "floating", dtype, None
        if value.dtype == torch.bool:
            return "boolean", dtype, None
        if value.dtype in _INTEGER_DTYPES:
            return "integer", dtype, None
        return "tensor", dtype, "unsupported_dtype"
    dtype = type(value).__qualname__
    if isinstance(value, (bool, np.bool_)):
        return "boolean", dtype, None
    if isinstance(value, (int, np.integer)):
        return "integer", dtype, None
    if value is None:
        return "none", dtype, None
    return "opaque", dtype, "unsupported_type"


def _first_float(value):
    for _, tensor in _output_leaves(value, {}):
        if isinstance(tensor, torch.Tensor) and _leaf_type(tensor)[0] == "floating":
            return tensor
    return None


def _sample(tensor, dtype=torch.float32):
    """Select a deterministic strided grid without flattening a full noncontiguous activation."""
    sizes = list(tensor.shape)
    strides = [1] * tensor.ndim
    while math.prod(sizes) > SAMPLE_LIMIT:
        axis = max(range(tensor.ndim), key=sizes.__getitem__)
        strides[axis] *= 2
        sizes[axis] = (tensor.shape[axis] + strides[axis] - 1) // strides[axis]
    view = tensor.detach()[tuple(slice(None, None, stride) for stride in strides)]
    # Always copy, including already contiguous small tensors. Queued samples must neither
    # retain the activation storage nor change if the pipeline mutates it after the hook.
    return view.to(dtype=dtype, copy=True, memory_format=torch.contiguous_format).view(-1)


def _interval(noise):
    if noise is None:
        return "outside_denoising"
    if noise < 1 / 3:
        return "low [0,1/3)"
    if noise < 2 / 3:
        return "middle [1/3,2/3)"
    return "high [2/3,1]"


class LayerTrace:
    """One capture run. Only the primary module object gets hooks, even when paths alias."""

    scope = {
        "coverage": "Every registered torch.nn.Module path in the loaded pipeline components, including containers. Forward counts belong to module objects. Shared aliases have no path-specific counts.",
        "visibility": "A missing forward call does not rule out direct methods, functional operations or fused kernels. See stage observations for decoder and scheduler methods.",
        "summaries": "The first eligible floating tensor keeps the module's primary stream. Other floating leaves have separate output_leaf streams covering their whole tensors. Known batch-major primary denoiser outputs use the conditioned item when a packed CFG pair is observed. Skip inputs have separate streams.",
        "output_paths": "The root path is empty. Typed JSON Pointer segments distinguish string keys (key:), integer keys (int_key:), sequence indices (index:) and dataclass fields (field:). Tildes and slashes use JSON Pointer escapes. Repeated tensor references appear at each observed path.",
        "output_census": "Leaf counts precede activation filters. Per-leaf filtered_calls counts omitted measurements. Module summary_calls and floating_output_calls count forwards. Boolean counts are exact. Integer extrema describe sampled values. Both aggregate selected calls and carry no decision semantics. Traversal-limit omissions count cutoffs. Unsupported leaves and schema-limit omissions count encountered occurrences.",
        "sampling": "Floating and integer leaves use all values up to the element limit, otherwise a deterministic strided grid. Each floating interval reports the average of per-call sample means and RMS values. Sparse features can be missed. Boolean tensors are reduced on-device to a single exact count.",
        "directional": "Average up to 16 strided token/spatial positions per channel, sample at most 64 channels with a regular stride, then adaptive-average pool adjacent channels to at most 16 coordinates. Per-region vectors average calls with identical layouts. Four- and five-dimensional outputs assume channel axis 1; token sequences use their last axis. cfg_delta is conditioned minus unconditional in those same coordinates and requires observed packed guidance and a batch-major contract.",
        "directional_width_limit": DIRECTION_WIDTH,
        "max_elements_per_call": SAMPLE_LIMIT,
        "max_pending_samples": TRANSFER_BATCH,
        "max_output_leaves_per_call": _OUTPUT_LEAVES,
        "max_output_depth": _OUTPUT_DEPTH,
        "max_output_nodes_per_call": _OUTPUT_NODES,
        "max_output_schemas_per_module": _OUTPUT_SCHEMAS,
        "max_output_key_length": _KEY_LENGTH,
    }

    def __init__(self, components, denoiser, filters, regions, semantic=None, *, conditional=True):
        self.denoiser = denoiser
        self.filters = filters
        self.detail = filters.get("_detail_sink")
        self.full_statistics = bool(filters.get("full_statistics"))
        self.scope = {**self.scope, "scalar_statistics": "full" if self.full_statistics else "grid"}
        if self.full_statistics:
            self.scope["max_elements_per_call"] = None
            self.scope["sampling"] = (
                "All elements of each selected floating output contribute to per-call mean and RMS, "
                "finite minima and maxima, and nonfinite counts. Integer ranges and Boolean counts "
                "use every selected element. Directional vectors retain the bounded channel grid."
            )
        self.regions = regions
        self.semantic = semantic or {}
        self.conditional = conditional
        self.rows = []
        self.objects = {}
        self.by_path = {}
        self.pending = []
        self.discrete_pending = []
        self.statistics = {}
        self.timestep = self.noise = None
        self.cfg_pair = False
        self.sequence = 0
        for component, root in sorted(components.items()):
            if not isinstance(root, torch.nn.Module):
                continue
            for name, module in root.named_modules(remove_duplicate=False):
                path = f"{component}.{name}" if name else component
                primary = self.objects.get(module)
                alias = primary["path"] if primary else None
                row = {
                    "path": path,
                    "component": component,
                    "type": type(module).__qualname__,
                    "canonical_path": alias or path,
                    "alias_of": alias,
                    "status": "alias" if alias else "forward_not_observed",
                    "forward_calls": None if alias else 0,
                    "completed_calls": None if alias else 0,
                    "summary_calls": None if alias else 0,
                    "floating_output_calls": None if alias else 0,
                    "output_leaves": None if alias else {},
                    "output_omissions": None if alias else {},
                    "first_call": None,
                    "last_call": None,
                }
                self.rows.append(row)
                self.by_path[path] = row
                if primary is None:
                    self.objects[module] = row

    def set_step(self, timestep, noise, *, cfg_pair=False):
        self.timestep, self.noise = timestep, noise
        self.cfg_pair = cfg_pair and self.conditional
        if self.detail is not None:
            self.detail.step(timestep, noise)

    def _selected(self, path, block, stream):
        for field, value in (("module", path), ("block", block), ("stream", stream)):
            pattern = self.filters.get(field)
            if pattern and value != pattern and not fnmatchcase(value, pattern):
                return False
        noise = self.noise if self.by_path[path]["component"] == self.denoiser else None
        minimum, maximum = self.filters.get("noise_min", 0.0), self.filters.get("noise_max", 1.0)
        if noise is None:
            return minimum == 0.0 and maximum == 1.0
        return minimum <= noise <= maximum

    def add(self, path, block, stream, value, *, conditioned=False):
        if not self._selected(path, block, stream):
            return False
        if (
            not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
            or not value.is_floating_point()
            or not value.numel()
        ):
            return False
        timed = self.by_path[path]["component"] == self.denoiser
        noise = self.noise if timed else None
        paired = timed and self.cfg_pair and conditioned and value.ndim >= 2 and value.shape[0] == 2
        original = value
        value, layout, vector, delta = _directional_tensors(value, paired)
        if self.detail is not None and self.detail.selected(path, stream, timed):
            self.detail.record(path, block, stream, original, value, timed, layout, vector, delta)
        sample = float_statistics(value) if self.full_statistics else _sample(value)
        measured = value.numel() if self.full_statistics else sample.numel()
        key = path, block, stream, _interval(noise)
        if key not in self.statistics:
            self.statistics[key] = {
                "module": path,
                "block": block,
                "stream": stream,
                "noise_interval": key[-1],
                "noise_level_min": noise,
                "noise_level_max": noise,
                "timesteps": set(),
                "calls": 0,
                "exact_calls": 0,
                "sampled_elements": 0,
                "source_elements": 0,
                "mean": 0.0,
                "rms": 0.0,
                "directional_layout": layout,
                "directional": [0.0] * vector.numel(),
            }
            if paired:
                self.statistics[key]["cfg_delta"] = [0.0] * vector.numel()
            if self.full_statistics:
                self.statistics[key].update(
                    minimum=None, maximum=None, nonfinite_elements=0, nonfinite_calls=0
                )
        item = self.statistics[key]
        if item["directional_layout"] != layout:
            item["directional_layout"] = None
            item["directional"] = None
            item.pop("cfg_delta", None)
            item["directional_status"] = "incompatible layouts across calls"
        if noise is not None:
            item["noise_level_min"] = min(item["noise_level_min"], noise)
            item["noise_level_max"] = max(item["noise_level_max"], noise)
            item["timesteps"].add(self.timestep)
        item["calls"] += 1
        item["exact_calls"] += int(value.numel() == measured)
        item["sampled_elements"] += measured
        item["source_elements"] += value.numel()
        if vector.device != sample.device:
            vector = vector.to(sample.device)
            if delta is not None:
                delta = delta.to(sample.device)
        self.pending.append((item, sample, vector, delta))
        if len(self.pending) + len(self.discrete_pending) >= TRANSFER_BATCH:
            self._flush()
        return True

    @staticmethod
    def _discrete_values(leaf, values, observed_elements):
        if leaf["kind"] == "boolean":
            true_count = values[0]
            leaf["true_count"] = leaf.get("true_count", 0) + true_count
            leaf["false_count"] = leaf.get("false_count", 0) + observed_elements - true_count
        else:
            low, high = min(values), max(values)
            leaf["sample_min"] = min(leaf.get("sample_min", low), low)
            leaf["sample_max"] = max(leaf.get("sample_max", high), high)

    def _record_discrete(self, leaf, value):
        if isinstance(value, torch.Tensor):
            source_size = value.numel()
            if value.dtype == torch.bool:
                sample = torch.count_nonzero(value.detach()).reshape(1)
                sample_size = source_size
            elif self.full_statistics:
                sample = integer_extrema(value)
                sample_size = source_size
            else:
                # Copy at the hook boundary and preserve integer precision through transfer.
                sample = _sample(value, dtype=value.dtype)
                sample_size = sample.numel()
            self.discrete_pending.append((leaf, sample, sample_size))
            if len(self.pending) + len(self.discrete_pending) >= TRANSFER_BATCH:
                self._flush()
        else:
            self._discrete_values(leaf, [int(value)], 1)
            sample_size = source_size = 1
        leaf["sampled_elements"] = leaf.get("sampled_elements", 0) + sample_size
        leaf["source_elements"] = leaf.get("source_elements", 0) + source_size
        leaf["summary_calls"] += 1

    def _record_outputs(self, row, module, args, kwargs, output):
        path = row["path"]
        semantic = self.semantic.get(path)
        block, primary_stream = semantic or (path, "module_output")
        has_float = summarized_float = False
        leaves, omissions = row["output_leaves"], row["output_omissions"]
        for pointer, value in _output_leaves(output, omissions):
            kind, dtype, reason = _leaf_type(value)
            primary = kind == "floating" and not has_float
            has_float |= primary
            key = pointer, kind, dtype, reason
            if key not in leaves:
                if len(leaves) >= _OUTPUT_SCHEMAS:
                    _count(omissions, "module_schema_limit")
                    continue
                leaves[key] = {
                    "path": pointer, "kind": kind, "dtype": dtype, "calls": 0,
                    "primary_calls": 0, "summary_calls": 0, "filtered_calls": 0,
                }
                if reason:
                    leaves[key]["omission_reason"] = reason
            leaf = leaves[key]
            leaf["calls"] += 1
            leaf["primary_calls"] += int(primary)
            stream = primary_stream if primary else "output_leaf" + pointer
            if reason:
                _count(omissions, reason)
            elif kind == "floating":
                batch_major = primary and (
                    bool(semantic) or (row["component"] == self.denoiser and
                                       _has_batch_contract(path, module, args, kwargs))
                )
                if self.add(path, block, stream, value, conditioned=batch_major):
                    leaf["summary_calls"] += 1
                    summarized_float = True
                else:
                    leaf["filtered_calls"] += 1
            elif kind in ("boolean", "integer"):
                if self._selected(path, block, stream):
                    self._record_discrete(leaf, value)
                else:
                    leaf["filtered_calls"] += 1
        row["floating_output_calls"] += int(has_float)
        row["summary_calls"] += int(summarized_float)

    def _flush(self):
        discrete_groups = defaultdict(list)
        for leaf, sample, sample_size in self.discrete_pending:
            discrete_groups[sample.device, sample.dtype].append((leaf, sample, sample_size))
        for entries in discrete_groups.values():
            values = torch.cat([sample for _, sample, _ in entries]).tolist()
            offset = 0
            for leaf, sample, sample_size in entries:
                end = offset + sample.numel()
                self._discrete_values(leaf, values[offset:end], sample_size)
                offset = end
        self.discrete_pending.clear()
        batches = defaultdict(list)
        for item, value, vector, delta in self.pending:
            batches[value.device, value.numel(), vector.numel(), delta is not None].append(
                (item, value, vector, delta)
            )
        devices = defaultdict(list)
        for (device, _, width, paired), entries in batches.items():
            items, samples, vectors, deltas = zip(*entries)
            values = torch.stack(samples)
            scalars = values[:, :2] if self.full_statistics else torch.stack(
                (values.mean(dim=1), values.square().mean(dim=1).sqrt()), dim=1
            )
            parts = [scalars, torch.stack(vectors)]
            if paired:
                parts.append(torch.stack(deltas))
            stats = torch.cat(parts, dim=1)
            # Pack groups of different widths for one transfer per device per flush.
            padded = nn.functional.pad(stats, (0, 2 + 2 * DIRECTION_WIDTH - stats.shape[1]))
            if self.full_statistics:
                padded = torch.cat((padded, values[:, 2:]), dim=1)
            devices[device].append((items, width, paired, padded))
        for groups in devices.values():
            rows = iter(torch.cat([group[-1] for group in groups]).tolist())
            for items, width, paired, _ in groups:
                for item in items:
                    row = next(rows)
                    item["mean"] += row[0]
                    item["rms"] += row[1]
                    if self.full_statistics:
                        low, high, nonfinite = row[-3:]
                        if math.isfinite(low):
                            item["minimum"] = low if item["minimum"] is None else min(item["minimum"], low)
                            item["maximum"] = high if item["maximum"] is None else max(item["maximum"], high)
                        item["nonfinite_elements"] += int(nonfinite)
                        item["nonfinite_calls"] += int(nonfinite > 0)
                    for key, offset in (("directional", 2), ("cfg_delta", 2 + width)):
                        if item.get(key) is not None and (key == "directional" or paired):
                            item[key] = [a + b for a, b in zip(item[key], row[offset:offset + width])]
        self.pending.clear()

    def _finish(self):
        self._flush()
        for _, stats in sorted(self.statistics.items()):
            for key in ("mean", "rms"):
                total = stats[key]
                stats[key] = total / stats["calls"] if math.isfinite(total) else None
            for key in ("directional", "cfg_delta"):
                if stats.get(key) is not None:
                    totals = stats[key]
                    stats[key] = [v / stats["calls"] for v in totals] if all(map(math.isfinite, totals)) else None
            stats["timesteps"] = sorted(stats["timesteps"])
            stats["noise_level"] = (
                stats["noise_level_min"]
                if stats["noise_level_min"] == stats["noise_level_max"]
                else None
            )
            stats["sampled_calls"] = stats["calls"] - stats["exact_calls"]
            self.regions.append(stats)
        for row in self.objects.values():
            row["output_leaves"] = list(row["output_leaves"].values())
            if row["forward_calls"]:
                row["status"] = (
                    "forward_completed"
                    if row["completed_calls"] == row["forward_calls"]
                    else "forward_incomplete"
                )

    @contextmanager
    def capture(self):
        def entered(module, args):
            self.sequence += 1
            row = self.objects[module]
            row["forward_calls"] += 1
            if row["first_call"] is None:
                row["first_call"] = self.sequence
            row["last_call"] = self.sequence

        def returned(module, args, kwargs, output):
            row = self.objects[module]
            row["completed_calls"] += 1
            self._record_outputs(row, module, args, kwargs, output)

        with ExitStack() as cleanup:
            for module in self.objects:
                cleanup.callback(module.register_forward_pre_hook(entered).remove)
                cleanup.callback(module.register_forward_hook(returned, with_kwargs=True).remove)
            try:
                yield
            finally:
                self._finish()
