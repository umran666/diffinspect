"""Forward-call coverage for registered modules and bounded on-device activation samples."""

from __future__ import annotations

import hashlib
import math
import operator
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager
from fnmatch import fnmatchcase
from functools import lru_cache

import torch
from torch import nn

SAMPLE_LIMIT = 256
TRANSFER_BATCH = 128
COUNTSKETCH_WIDTH = 64
DIRECTION_WIDTH = COUNTSKETCH_WIDTH
_POSITION_SAMPLES = 16


def _validate_sketch_dims(width: int, sketch_dim: int) -> tuple[int, int]:
    if isinstance(width, bool) or isinstance(sketch_dim, bool):
        raise ValueError("width and sketch_dim must be positive integers")
    w, sd = operator.index(width), operator.index(sketch_dim)
    if w <= 0 or sd <= 0:
        raise ValueError("width and sketch_dim must be positive integers")
    return w, sd


@lru_cache(maxsize=64)
def _cached_countsketch_basis(
    width: int, sketch_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width, sketch_dim = _validate_sketch_dims(width, sketch_dim)
    if width <= sketch_dim:
        return (
            torch.arange(width, dtype=torch.long),
            torch.ones(width, dtype=torch.float32),
            torch.ones(width, dtype=torch.float32),
        )
    # Deterministic SHA-256 permutation + signs guarantees non-empty buckets when width > sketch_dim,
    # so 1/sqrt(m_b) row scaling produces exact orthonormal rows (Q @ Q.T == I_k).
    order = sorted(
        range(width),
        key=lambda c: hashlib.sha256(
            f"diffinspect:cs:order:v1:{width}:{sketch_dim}:{c}".encode()
        ).digest(),
    )
    buckets = torch.empty(width, dtype=torch.long)
    signs = torch.empty(width, dtype=torch.float32)
    for idx, ch in enumerate(order):
        buckets[ch] = idx % sketch_dim
        sign_byte = hashlib.sha256(
            f"diffinspect:cs:sign:v1:{width}:{sketch_dim}:{ch}".encode()
        ).digest()[0]
        signs[ch] = 1.0 if (sign_byte & 1) else -1.0
    counts = torch.bincount(buckets, minlength=sketch_dim).to(torch.float32)
    scale = counts.rsqrt()
    return buckets, signs, scale


def countsketch_basis(
    width: int, sketch_dim: int = COUNTSKETCH_WIDTH
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return deterministic (buckets, signs, scale) with Q @ Q.T == I_min(width, sketch_dim)."""
    w, sd = _validate_sketch_dims(width, sketch_dim)
    buckets, signs, scale = _cached_countsketch_basis(w, sd)
    return buckets.clone(), signs.clone(), scale.clone()


def lift_direction(
    sketch_vec: torch.Tensor,
    width: int,
    sketch_dim: int = COUNTSKETCH_WIDTH,
) -> torch.Tensor:
    """Lift a CountSketch direction u_hat back to C channels via Q^T u_hat."""
    vec = torch.as_tensor(sketch_vec)
    if vec.ndim == 0:
        raise ValueError("sketch_vec must have at least 1 dimension")
    w, sd = _validate_sketch_dims(width, sketch_dim)
    buckets, signs, scale = _cached_countsketch_basis(w, sd)
    expected_dim = scale.numel()
    if vec.shape[-1] != expected_dim:
        raise ValueError(
            f"Expected sketch dimension {expected_dim} for width={w}, got {vec.shape[-1]}"
        )
    work_dtype = torch.float64 if vec.dtype == torch.float64 else torch.float32
    vec_work = vec.to(dtype=work_dtype)
    if w <= sd:
        return vec_work.clone() if vec_work is vec else vec_work
    device = vec_work.device
    buckets = buckets.to(device=device)
    signs = signs.to(device=device, dtype=work_dtype)
    scale = scale.to(device=device, dtype=work_dtype)
    return (vec_work * scale).index_select(-1, buckets) * signs


def _countsketch_project(
    channel_means: torch.Tensor, sketch_dim: int = COUNTSKETCH_WIDTH
) -> torch.Tensor:
    width = channel_means.shape[0]
    if width <= sketch_dim:
        return channel_means
    buckets, signs, scale = _cached_countsketch_basis(width, sketch_dim)
    device = channel_means.device
    if device.type != "cpu":
        buckets = buckets.to(device=device)
        signs = signs.to(device=device)
        scale = scale.to(device=device)
    out = channel_means.new_zeros(sketch_dim)
    out.scatter_add_(0, buckets, channel_means * signs)
    return out * scale


def _resolve_token_mask(token_mask, seq_len: int) -> torch.Tensor | None:
    if token_mask is None:
        return None
    if isinstance(token_mask, torch.Tensor):
        flat = token_mask.detach().reshape(-1)
        return flat.bool() if flat.numel() == seq_len else None
    if isinstance(token_mask, Sequence) and not isinstance(token_mask, (str, bytes)):
        masks = [
            m.detach().reshape(-1).bool()
            for m in token_mask
            if isinstance(m, torch.Tensor)
        ]
        if not masks:
            return None
        for m in masks:
            if m.numel() == seq_len:
                return m
        if sum(m.numel() for m in masks) == seq_len:
            return torch.cat(masks)
        # SD3 concatenates CLIP-L and CLIP-G along channels, then T5 along sequence.
        if (
            len(masks) == 3
            and masks[0].numel() == masks[1].numel()
            and masks[0].numel() + masks[2].numel() == seq_len
        ):
            return torch.cat((masks[0] | masks[1], masks[2]))
    return None


def _apply_token_mask(tensor: torch.Tensor, axis: int, token_mask):
    if token_mask is None or tensor.ndim != 3 or axis != 2:
        return tensor, False
    mask = _resolve_token_mask(token_mask, tensor.shape[1])
    if mask is None or not bool(mask.any().item()):
        return tensor, False
    return tensor.detach()[:, mask.to(device=tensor.device), :], True


def _channel_axis(value: torch.Tensor, channel_axis: int | None) -> int:
    axis = (
        channel_axis
        if channel_axis is not None
        else (1 if value.ndim in (4, 5) else max(0, value.ndim - 1))
    )
    if value.ndim > 0 and axis < 0:
        axis += value.ndim
    return axis


def _channel_vector(tensor, axis, token_mask=None):
    """Average a deterministic spatial/token grid, then apply orthonormal CountSketch."""
    if tensor.ndim == 0:
        return tensor.detach().reshape(1).float()
    if axis < 0:
        axis += tensor.ndim
    masked, _ = _apply_token_mask(tensor, axis, token_mask)
    view = masked.detach().movedim(axis, 0)
    steps = [1] * (view.ndim - 1)
    sizes = list(view.shape[1:])
    while math.prod(sizes) > _POSITION_SAMPLES:
        i = max(range(len(sizes)), key=sizes.__getitem__)
        steps[i] *= 2
        sizes[i] = (view.shape[i + 1] + steps[i] - 1) // steps[i]
    sampled = view[(slice(None), *(slice(None, None, s) for s in steps))]
    channel_means = sampled.float().reshape(sampled.shape[0], -1).mean(dim=1)
    return _countsketch_project(channel_means)


def _format_layout(
    scope: str,
    target_shape: torch.Size,
    axis: int,
    width: int,
    *,
    masked: bool,
) -> str:
    shape = "x".join(map(str, target_shape)) or "scalar"
    layout = f"channel_grid_v1/{scope}/{shape}/axis={axis}/width={width}"
    return f"{layout}/token_masked" if masked else layout


def _cfg_delta_and_ratio(
    cond_vec: torch.Tensor, uncond_vec: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
    uvec = uncond_vec.to(device=cond_vec.device, dtype=cond_vec.dtype)
    if uvec.shape != cond_vec.shape:
        return None, None
    delta = cond_vec - uvec
    delta_norm = torch.linalg.vector_norm(delta.float())
    uncond_norm = torch.linalg.vector_norm(uvec.float())
    return delta, delta_norm / (uncond_norm + 1e-8)


def _directional_tensors(
    value,
    cfg_pair=False,
    channel_axis=None,
    token_mask=None,
    uncond_value=None,
    *,
    uncond_vector=None,
):
    # NCHW/NCDHW for images; BF/BTD for feature and token sequences. The fixture's
    # unbatched 1-D output is a feature vector. Preserve the chosen axis and shape in JSON.
    axis = _channel_axis(value, channel_axis)
    has_uncond = uncond_value is not None or uncond_vector is not None
    if cfg_pair and not has_uncond:
        if value.ndim < 2 or value.shape[0] != 2:
            raise ValueError("cfg_pair requires leading batch dimension of size 2")
        target = value[1:2]
        uncond = value[:1]
    else:
        target = value
        uncond = uncond_value

    paired = cfg_pair or has_uncond
    masked_target, masked = _apply_token_mask(target, axis, token_mask)
    vector = _channel_vector(masked_target, axis)

    delta = None
    ratio = None
    if paired:
        if uncond_vector is not None:
            uvec = uncond_vector
        else:
            u_axis = _channel_axis(uncond, channel_axis)
            uvec = _channel_vector(uncond, u_axis, token_mask=token_mask)
        delta, ratio = _cfg_delta_and_ratio(vector, uvec)
        if delta is None:
            paired = False

    scope = "cfg_conditioned" if paired else "whole_output"
    layout = _format_layout(scope, target.shape, axis, vector.numel(), masked=masked)
    return masked_target, layout, vector, delta, ratio


def directional_features(
    value,
    *,
    cfg_pair=False,
    channel_axis=None,
    token_mask=None,
    uncond_value=None,
):
    """Summarize one observed tensor; cfg_pair or uncond_value pairs uncond/cond branches."""
    _, layout, vector, delta, ratio = _directional_tensors(
        value,
        cfg_pair=cfg_pair,
        channel_axis=channel_axis,
        token_mask=token_mask,
        uncond_value=uncond_value,
    )
    features = {"directional_layout": layout}
    vec_vals = vector.tolist()
    vec_finite = all(map(math.isfinite, vec_vals))
    features["directional"] = vec_vals if vec_finite else None
    if delta is not None:
        delta_vals = delta.tolist()
        ratio_val = float(ratio.item())
        if vec_finite and all(map(math.isfinite, delta_vals)) and math.isfinite(ratio_val):
            features["cfg_delta"] = delta_vals
            features["cfg_delta_ratio"] = ratio_val
        else:
            features["cfg_delta"] = None
            features["cfg_delta_ratio"] = None
    return features


_BATCH_PRESERVING = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.Linear,
    nn.GroupNorm,
    nn.LayerNorm,
    nn.SiLU,
    nn.GELU,
    nn.ReLU,
    nn.Mish,
    nn.Dropout,
    nn.Identity,
    nn.Sequential,
    *((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ()),
)
_BATCH_CONTRACT_PREFIXES = (
    "down_blocks.",
    "up_blocks.",
    "mid_block.",
    "transformer_blocks.",
    "single_transformer_blocks.",
    "conv_in",
    "conv_out",
    "conv_norm_out",
    "conv_act",
    "proj_in",
    "proj_out",
    "context_embedder",
    "caption_projection",
    "add_embedding",
    "attn1",
    "attn2",
    "attn",
)
_ARCHITECTURAL_BATCH_TYPES = {
    "Attention",
    "BasicTransformerBlock",
    "SD3TransformerBlock",
    "JointTransformerBlock",
    "FluxTransformerBlock",
    "FluxSingleTransformerBlock",
    "PixArtAlphaTextProjection",
    "TimestepEmbedding",
    "AdaLayerNorm",
    "AdaLayerNormZero",
    "AdaLayerNormZeroSingle",
    "AdaLayerNormContinuous",
    "RMSNorm",
    "GELU",
    "ApproximateGELU",
    "FeedForward",
    "GEGLU",
    "SwiGLU",
    "ResnetBlock2D",
    "DownBlock2D",
    "UpBlock2D",
    "MidBlock2D",
    "CrossAttnDownBlock2D",
    "CrossAttnUpBlock2D",
    "UNetMidBlock2DCrossAttn",
}


def _matches_batch_prefix(relative: str) -> bool:
    if relative.startswith(_BATCH_CONTRACT_PREFIXES):
        head = relative.split(".", 1)[0]
        if head.startswith("attn") and head not in {"attn", "attn1", "attn2"}:
            return False
        return True
    return any(part in {"attn1", "attn2", "attn"} for part in relative.split("."))


def _is_batch_preserving_module(relative: str, module: nn.Module) -> bool:
    if isinstance(module, nn.Embedding):
        return False
    if isinstance(module, _BATCH_PRESERVING):
        return True
    if type(module).__name__ in _ARCHITECTURAL_BATCH_TYPES:
        return True
    parts = relative.split(".")
    if len(parts) == 2 and parts[0] in {
        "down_blocks",
        "up_blocks",
        "transformer_blocks",
        "single_transformer_blocks",
    }:
        return True
    if relative in {"mid_block", "context_embedder", "caption_projection", "add_embedding"}:
        return True
    return parts[-1] in {"attn1", "attn2", "attn"}


def _has_batch_contract(path, module, args, kwargs, *, batch_size=2):
    # Only the denoiser calls this test. A leading batch dimension alone can
    # represent positions, frequencies or a shared embedding lookup.
    relative = path.partition(".")[2]
    if not relative:
        return True
    if not _matches_batch_prefix(relative):
        return False
    if not _is_batch_preserving_module(relative, module):
        return False
    first = (
        args[0]
        if args
        else kwargs.get(
            "hidden_states",
            kwargs.get("input", kwargs.get("sample", kwargs.get("caption"))),
        )
    )
    return isinstance(first, torch.Tensor) and first.ndim >= 2 and first.shape[0] == batch_size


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
        "summaries": "First dense floating tensor in each completed forward. Known batch-major denoiser outputs use the conditioned item when a packed or sequential CFG pair is observed. Other outputs cover the whole observed tensor. Skip inputs have separate streams.",
        "sampling": "All values up to the element limit, otherwise a deterministic strided grid. Each interval reports the average of per-call sample means and RMS values. Sparse features can be missed.",
        "directional": "Average up to 16 strided token/spatial positions per channel (restricted to active token-mask positions for matching 3D sequence tensors), preserve all channels up to 64 identically, and project wider channels via deterministic SHA-256-seeded orthonormal CountSketch (Q @ Q.T = I_64). Per-region vectors average calls with identical layouts. Four- and five-dimensional outputs assume channel axis 1; token sequences use their last axis. cfg_delta is conditioned minus unconditional and cfg_delta_ratio is ||cfg_delta||_2 / (||uncond||_2 + 1e-8), requiring observed packed or sequential guidance and a batch-major contract.",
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
        self.sequential_cfg = False
        self.call_phase = None
        self.sequence = 0
        self._seq_step_key = None
        self._seq_pair_counts = defaultdict(int)
        self._phase_calls = defaultdict(int)
        self._seq_buffer = {}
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

    def set_step(
        self,
        timestep,
        noise,
        *,
        cfg_pair=False,
        sequential_cfg=False,
        call_phase=None,
    ):
        if call_phase not in (None, "uncond", "cond"):
            raise ValueError(
                f"Unsupported call_phase {call_phase!r}; expected None, 'uncond', or 'cond'"
            )
        step_key = (timestep, noise)
        if not sequential_cfg or not self.conditional or step_key != self._seq_step_key:
            self._flush_unpaired_sequential()
            self._seq_pair_counts.clear()
        if call_phase is not None or step_key != self._seq_step_key or not sequential_cfg:
            self._phase_calls.clear()
        self._seq_step_key = step_key
        self.timestep, self.noise = timestep, noise
        self.cfg_pair = bool(cfg_pair and self.conditional)
        self.sequential_cfg = bool(sequential_cfg and self.conditional)
        self.call_phase = call_phase

    def _selected(self, path, block, stream):
        return all(
            fnmatchcase(value, self.filters.get(field) or "*")
            for field, value in (("module", path), ("block", block), ("stream", stream))
        )

    def _enqueue_observation(
        self,
        path: str,
        block: str,
        stream: str,
        noise: float | None,
        timestep,
        sample: torch.Tensor,
        source_elements: int,
        layout: str,
        vector: torch.Tensor,
        delta: torch.Tensor | None,
        ratio: torch.Tensor | None,
    ):
        paired = delta is not None
        key = (path, block, stream, _interval(noise))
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
                self.statistics[key]["cfg_delta_ratio"] = 0.0
        item = self.statistics[key]
        if item["directional_layout"] != layout:
            item["directional_layout"] = None
            item["directional"] = None
            item.pop("cfg_delta", None)
            item.pop("cfg_delta_ratio", None)
            item["directional_status"] = "incompatible layouts across calls"
        elif paired != ("cfg_delta" in item):
            item.pop("cfg_delta", None)
            item.pop("cfg_delta_ratio", None)
        if noise is not None:
            item["noise_level_min"] = min(item["noise_level_min"], noise)
            item["noise_level_max"] = max(item["noise_level_max"], noise)
            item["timesteps"].add(timestep)
        item["calls"] += 1
        item["exact_calls"] += int(source_elements == sample.numel())
        item["sampled_elements"] += sample.numel()
        item["source_elements"] += source_elements
        self.pending.append((item, sample, vector, delta, ratio))
        if len(self.pending) >= TRANSFER_BATCH:
            self._flush()

    def _flush_unpaired_sequential(self):
        for entry in self._seq_buffer.values():
            if entry["role"] != "cond":
                continue
            self._enqueue_observation(
                path=entry["path"],
                block=entry["block"],
                stream=entry["stream"],
                noise=entry["noise"],
                timestep=entry["timestep"],
                sample=entry["sample"],
                source_elements=entry["source_elements"],
                layout=entry["layout_whole"],
                vector=entry["vector"],
                delta=None,
                ratio=None,
            )
        self._seq_buffer.clear()

    def _sequential_step(self, path, block, stream, value, noise, interval, token_mask):
        region_key = (path, block, stream, interval)
        if self.call_phase is not None:
            role = self.call_phase
            step_call_idx = self._phase_calls[region_key]
            self._phase_calls[region_key] = step_call_idx + 1
        else:
            count = self._seq_pair_counts[region_key]
            self._seq_pair_counts[region_key] = count + 1
            role = "uncond" if count % 2 == 0 else "cond"
            step_call_idx = count // 2
        buf_key = (*region_key, step_call_idx)
        axis = _channel_axis(value, None)

        if role == "uncond":
            uvec = _channel_vector(value, axis, token_mask=token_mask)
            existing = self._seq_buffer.get(buf_key)
            if existing is not None and existing["role"] == "cond":
                self._seq_buffer.pop(buf_key)
                delta, ratio = _cfg_delta_and_ratio(existing["vector"], uvec)
                layout = existing["layout_cond"] if delta is not None else existing["layout_whole"]
                self._enqueue_observation(
                    path=existing["path"],
                    block=existing["block"],
                    stream=existing["stream"],
                    noise=existing["noise"],
                    timestep=existing["timestep"],
                    sample=existing["sample"],
                    source_elements=existing["source_elements"],
                    layout=layout,
                    vector=existing["vector"],
                    delta=delta,
                    ratio=ratio,
                )
            else:
                self._seq_buffer[buf_key] = {"role": "uncond", "vector": uvec}
            return True

        existing = self._seq_buffer.pop(buf_key, None)
        if existing is not None and existing["role"] == "uncond":
            masked_target, layout, vector, delta, ratio = _directional_tensors(
                value,
                token_mask=token_mask,
                uncond_vector=existing["vector"],
            )
            sample = _sample(masked_target)
            self._enqueue_observation(
                path=path,
                block=block,
                stream=stream,
                noise=noise,
                timestep=self.timestep,
                sample=sample,
                source_elements=masked_target.numel(),
                layout=layout,
                vector=vector,
                delta=delta,
                ratio=ratio,
            )
            return True

        masked_target, masked = _apply_token_mask(value, axis, token_mask)
        vector = _channel_vector(masked_target, axis)
        sample = _sample(masked_target)
        if self.call_phase == "cond":
            self._seq_buffer[buf_key] = {
                "role": "cond",
                "path": path,
                "block": block,
                "stream": stream,
                "noise": noise,
                "timestep": self.timestep,
                "sample": sample,
                "source_elements": masked_target.numel(),
                "vector": vector,
                "layout_whole": _format_layout(
                    "whole_output", value.shape, axis, vector.numel(), masked=masked
                ),
                "layout_cond": _format_layout(
                    "cfg_conditioned", value.shape, axis, vector.numel(), masked=masked
                ),
            }
        else:
            layout = _format_layout("whole_output", value.shape, axis, vector.numel(), masked=masked)
            self._enqueue_observation(
                path=path,
                block=block,
                stream=stream,
                noise=noise,
                timestep=self.timestep,
                sample=sample,
                source_elements=masked_target.numel(),
                layout=layout,
                vector=vector,
                delta=None,
                ratio=None,
            )
        return True

    def add(
        self,
        path,
        block,
        stream,
        value,
        *,
        conditioned=False,
        uncond_value=None,
        token_mask=None,
    ):
        if not self._selected(path, block, stream):
            return False
        if (
            not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
            or not value.is_floating_point()
            or not value.numel()
        ):
            return False
        timed = self.by_path.get(path, {}).get("component") == self.denoiser
        noise = self.noise if timed else None
        minimum, maximum = self.filters.get("noise_min", 0.0), self.filters.get("noise_max", 1.0)
        if noise is None:
            if minimum != 0.0 or maximum != 1.0:
                return False
        elif not minimum <= noise <= maximum:
            return False

        interval = _interval(noise)
        explicit_uncond = (
            uncond_value is not None
            and self.conditional
            and isinstance(uncond_value, torch.Tensor)
            and uncond_value.layout == torch.strided
            and uncond_value.is_floating_point()
            and uncond_value.numel() > 0
        )
        if explicit_uncond:
            masked_target, layout, vector, delta, ratio = _directional_tensors(
                value,
                token_mask=token_mask,
                uncond_value=uncond_value,
            )
        elif timed and self.cfg_pair and conditioned and value.ndim >= 2 and value.shape[0] == 2:
            masked_target, layout, vector, delta, ratio = _directional_tensors(
                value,
                cfg_pair=True,
                token_mask=token_mask,
            )
        elif timed and self.sequential_cfg and conditioned:
            return self._sequential_step(
                path, block, stream, value, noise, interval, token_mask
            )
        else:
            masked_target, layout, vector, delta, ratio = _directional_tensors(
                value,
                cfg_pair=False,
                token_mask=token_mask,
            )

        sample = _sample(masked_target)
        self._enqueue_observation(
            path=path,
            block=block,
            stream=stream,
            noise=noise,
            timestep=self.timestep,
            sample=sample,
            source_elements=masked_target.numel(),
            layout=layout,
            vector=vector,
            delta=delta,
            ratio=ratio,
        )
        return True

    def _flush(self):
        if not self.pending:
            return
        batches = defaultdict(list)
        for item, value, vector, delta, ratio in self.pending:
            batches[value.device, value.numel(), vector.numel(), delta is not None].append(
                (item, value, vector, delta, ratio)
            )
        devices = defaultdict(list)
        for (device, _, width, paired), entries in batches.items():
            items, samples, vectors, deltas, ratios = zip(*entries)
            values = torch.stack(samples)
            mean_col = values.mean(dim=1)
            rms_col = values.square().mean(dim=1).sqrt()
            ratio_col = (
                torch.stack(ratios).to(dtype=torch.float32, device=values.device)
                if paired
                else values.new_zeros(len(entries), dtype=torch.float32)
            )
            scalars = torch.stack((mean_col, rms_col, ratio_col), dim=1)
            parts = [scalars, torch.stack(vectors)]
            if paired:
                parts.append(torch.stack(deltas))
            stats = torch.cat(parts, dim=1)
            # Pack groups of different widths for one transfer per device per flush.
            padded = nn.functional.pad(stats, (0, 3 + 2 * DIRECTION_WIDTH - stats.shape[1]))
            devices[device].append((items, width, paired, padded))
        for groups in devices.values():
            rows = iter(torch.cat([group[-1] for group in groups]).tolist())
            for items, width, paired, _ in groups:
                for item in items:
                    row = next(rows)
                    item["mean"] += row[0]
                    item["rms"] += row[1]
                    if paired and "cfg_delta_ratio" in item:
                        item["cfg_delta_ratio"] += row[2]
                    for key, offset in (("directional", 3), ("cfg_delta", 3 + width)):
                        if item.get(key) is not None and (key == "directional" or paired):
                            item[key] = [a + b for a, b in zip(item[key], row[offset:offset + width])]
        self.pending.clear()

    def _finish(self):
        self._flush_unpaired_sequential()
        self._flush()
        for _, stats in sorted(self.statistics.items()):
            for key in ("mean", "rms", "cfg_delta_ratio"):
                if key in stats:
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
            expected_batch = 1 if (self.sequential_cfg and not self.cfg_pair) else 2
            batch_major = bool(semantic) or (
                row["component"] == self.denoiser
                and _has_batch_contract(path, module, args, kwargs, batch_size=expected_batch)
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
