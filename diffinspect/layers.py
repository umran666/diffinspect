"""Forward-call coverage for registered modules and bounded on-device activation samples."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from fnmatch import fnmatchcase

import torch
from torch import nn

SAMPLE_LIMIT = 256
TRANSFER_BATCH = 128
DIRECTION_WIDTH = 16
_CHANNEL_SAMPLES = 64
_POSITION_SAMPLES = 16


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


def _first_float(value):
    if isinstance(value, torch.Tensor):
        if value.layout == torch.strided and value.is_floating_point() and value.numel():
            return value
    elif isinstance(value, (tuple, list, Mapping)):
        for child in value.values() if isinstance(value, Mapping) else value:
            result = _first_float(child)
            if result is not None:
                return result
    return None


def _sample(tensor):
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
    return view.to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format).view(-1)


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
        "summaries": "First dense floating tensor in each completed forward. Known batch-major denoiser outputs use the conditioned item when a packed CFG pair is observed. Other outputs cover the whole observed tensor. Skip inputs have separate streams.",
        "sampling": "All values up to the element limit, otherwise a deterministic strided grid. Each interval reports the average of per-call sample means and RMS values. Sparse features can be missed.",
        "directional": "Average up to 16 strided token/spatial positions per channel, sample at most 64 channels with a regular stride, then adaptive-average pool adjacent channels to at most 16 coordinates. Per-region vectors average calls with identical layouts. Four- and five-dimensional outputs assume channel axis 1; token sequences use their last axis. cfg_delta is conditioned minus unconditional in those same coordinates and requires observed packed guidance and a batch-major contract.",
        "directional_width_limit": DIRECTION_WIDTH,
        "max_elements_per_call": SAMPLE_LIMIT,
        "max_pending_samples": TRANSFER_BATCH,
    }

    def __init__(self, components, denoiser, filters, regions, semantic=None, *, conditional=True):
        self.denoiser = denoiser
        self.filters = filters
        self.regions = regions
        self.semantic = semantic or {}
        self.conditional = conditional
        self.rows = []
        self.objects = {}
        self.by_path = {}
        self.pending = []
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

    def _selected(self, path, block, stream):
        return all(
            fnmatchcase(value, self.filters.get(field) or "*")
            for field, value in (("module", path), ("block", block), ("stream", stream))
        )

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
        minimum, maximum = self.filters.get("noise_min", 0.0), self.filters.get("noise_max", 1.0)
        if noise is None:
            if minimum != 0.0 or maximum != 1.0:
                return False
        elif not minimum <= noise <= maximum:
            return False
        paired = timed and self.cfg_pair and conditioned and value.ndim >= 2 and value.shape[0] == 2
        value, layout, vector, delta = _directional_tensors(value, paired)
        sample = _sample(value)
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
        item["exact_calls"] += int(value.numel() == sample.numel())
        item["sampled_elements"] += sample.numel()
        item["source_elements"] += value.numel()
        self.pending.append((item, sample, vector, delta))
        if len(self.pending) >= TRANSFER_BATCH:
            self._flush()
        return True

    def _flush(self):
        batches = defaultdict(list)
        for item, value, vector, delta in self.pending:
            batches[value.device, value.numel(), vector.numel(), delta is not None].append(
                (item, value, vector, delta)
            )
        devices = defaultdict(list)
        for (device, _, width, paired), entries in batches.items():
            items, samples, vectors, deltas = zip(*entries)
            values = torch.stack(samples)
            scalars = torch.stack((values.mean(dim=1), values.square().mean(dim=1).sqrt()), dim=1)
            parts = [scalars, torch.stack(vectors)]
            if paired:
                parts.append(torch.stack(deltas))
            stats = torch.cat(parts, dim=1)
            # Pack groups of different widths for one transfer per device per flush.
            padded = nn.functional.pad(stats, (0, 2 + 2 * DIRECTION_WIDTH - stats.shape[1]))
            devices[device].append((items, width, paired, padded))
        for groups in devices.values():
            rows = iter(torch.cat([group[-1] for group in groups]).tolist())
            for items, width, paired, _ in groups:
                for item in items:
                    row = next(rows)
                    item["mean"] += row[0]
                    item["rms"] += row[1]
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
            tensor = _first_float(output)
            if tensor is None:
                return
            row["floating_output_calls"] += 1
            path = row["path"]
            semantic = self.semantic.get(path)
            block, stream = semantic or (path, "module_output")
            batch_major = bool(semantic) or (
                row["component"] == self.denoiser and _has_batch_contract(path, module, args, kwargs)
            )
            if self.add(path, block, stream, tensor, conditioned=batch_major):
                row["summary_calls"] += 1

        with ExitStack() as cleanup:
            for module in self.objects:
                cleanup.callback(module.register_forward_pre_hook(entered).remove)
                cleanup.callback(module.register_forward_hook(returned, with_kwargs=True).remove)
            try:
                yield
            finally:
                self._finish()
