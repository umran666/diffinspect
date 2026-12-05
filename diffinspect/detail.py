"""Opt-in, byte-bounded selected activations. The default trace installs no additional hooks."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path


def add_detail_options(parser):
    group = parser.add_argument_group("selected timestep and activation capture")
    group.add_argument("--detail-module", action="append", help="module path or glob; repeat for additional paths")
    group.add_argument("--detail-stream", action="append", help="stream name or glob; repeat to select more")
    group.add_argument("--detail-mode", choices=("summary", "grid", "exact", "positions"))
    group.add_argument("--detail-timestep-min", type=float, help="inclusive native scheduler timestep")
    group.add_argument("--detail-timestep-max", type=float, help="inclusive native scheduler timestep")
    group.add_argument("--detail-channel", type=int, action="append", help="channel index to retain; repeatable")
    group.add_argument("--detail-channel-axis", type=int, help="explicit channel axis in the selected tensor")
    group.add_argument("--detail-grid-values", type=int, help="maximum measured grid elements per tensor (default 4096)")
    for kind, size in (("tensor", "256 KiB"), ("case", "2 MiB"), ("run", "16 MiB")):
        group.add_argument(f"--detail-{kind}-bytes", type=int, help=f"encoded byte limit per {kind} (default {size})")


def detail_config(args):
    options = {k.removeprefix("detail_"): v for k, v in vars(args).items() if k.startswith("detail_") and v is not None}
    if not options:
        return None
    config = {"stream": ["*"], "mode": "grid", "channel": [], "channel_axis": None,
              "timestep_min": None, "timestep_max": None, "grid_values": 4096,
              "tensor_bytes": 256 * 1024, "case_bytes": 2 * 1024**2, "run_bytes": 16 * 1024**2, **options}
    if not config.get("module") or not all(config["module"] + config["stream"]):
        raise ValueError("selected capture requires at least one nonempty --detail-module and nonempty stream globs")
    if any(config[key] <= 0 for key in ("tensor_bytes", "case_bytes", "run_bytes", "grid_values")):
        raise ValueError("detail byte budgets and grid-values must be positive")
    if any(i < 0 for i in config["channel"]):
        raise ValueError("detail channel indices must be nonnegative")
    config["channel"] = sorted(set(config["channel"]))
    lo, hi = config["timestep_min"], config["timestep_max"]
    if any(x is not None and not math.isfinite(x) for x in (lo, hi)) or (lo is not None and hi is not None and lo > hi):
        raise ValueError("detail timestep bounds must be finite and ordered")
    return config


def _compact(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False, ensure_ascii=True).encode()


def _grid(shape, limit):
    strides = [1] * len(shape)
    sizes = list(shape)
    while math.prod(sizes) > limit:
        axis = max(range(len(shape)), key=sizes.__getitem__)
        strides[axis] *= 2
        sizes[axis] = (shape[axis] + strides[axis] - 1) // strides[axis]
    return strides


def _finite_vector(tensor):
    if tensor is None:
        return None
    values = tensor.detach().tolist()
    return values if all(map(math.isfinite, values)) else None


def _position_statistics(grid, axis):
    """Reduce each sampled channel vector before rounding its mean and RMS to float32."""
    import torch

    values = (grid.cpu() if grid.device.type == "mps" else grid).double()
    mean = (values / values.size(axis)).sum(axis).float()
    rms = values.square().mean(axis).sqrt_().float()
    return torch.stack((mean, rms), dim=-1)


class DetailRun:
    def __init__(self, root, config):
        self.directory = Path(root) / "activations"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.bytes = 0

    def trace(self, trace_case, backend, case, settings, filters, root, fixture):
        with DetailCase(self) as sink:
            row = trace_case(backend, case, settings, {**filters, "_detail_sink": sink}, root, fixture)
        row["detail_capture"] = sink.result
        return row


class DetailCase:
    def __init__(self, run):
        self.run = run
        self.config = run.config
        self.bytes = self.lines = self.steps = self.records = self.selected_calls = 0
        self.skipped = Counter()
        self.timestep = self.noise = None
        self.digest = hashlib.sha256()
        self.write_error = None

    def __enter__(self):
        self.file = tempfile.NamedTemporaryFile(dir=self.run.directory, suffix=".partial", delete=False)
        return self

    def __exit__(self, kind, error, tb):
        path = Path(self.file.name)
        try:
            self.file.close()
            if self.write_error is not None:
                raise self.write_error
            if kind is not None:
                return
            artifact = None
            if self.bytes:
                digest = self.digest.hexdigest()
                dest = self.run.directory / (digest + ".jsonl")
                os.replace(path, dest)
                artifact = {"path": "activations/" + dest.name, "sha256": digest, "bytes": self.bytes}
            self.result = {
                "format": "diffinspect.selected.v1", "artifact": artifact, "denoiser_calls": self.steps,
                "selected_calls": self.selected_calls, "recorded_calls": self.records,
                "omissions": dict(sorted(self.skipped.items())), "module_globs": self.config["module"],
                "stream_globs": self.config["stream"], "timestep_min": self.config["timestep_min"],
                "timestep_max": self.config["timestep_max"],
            }
        finally:
            if not hasattr(self, "result"):
                self.run.bytes -= self.bytes
            path.unlink(missing_ok=True)

    def _capacity(self, tensor=True):
        limits = {"case_byte_budget": self.config["case_bytes"] - self.bytes,
                  "run_byte_budget": self.config["run_bytes"] - self.run.bytes}
        if tensor:
            limits["tensor_byte_budget"] = self.config["tensor_bytes"]
        reason = min(limits, key=limits.get)
        return limits[reason], reason

    def _write(self, record, payload=None):
        """Stream base64 in multiples of three bytes; no tensor-sized encoded copy."""
        header = _compact(record)
        length = 0 if payload is None else payload.nbytes
        if payload is not None:
            header = header[:-1] + b',"data":"'
        end = b'"}\n' if payload is not None else b"\n"
        total = len(header) + len(end) + 4 * ((length + 2) // 3)
        capacity, reason = self._capacity(record["kind"] != "step")
        if total > capacity:
            return reason
        def write(chunk):
            try:
                self.file.write(chunk)
            except OSError as error:
                # The native pipeline may collect a hook exception as a generation error.
                # Do not publish a partial JSON line or return a successful write receipt.
                self.write_error = error
                raise
            self.digest.update(chunk)
        write(header)
        for start in range(0, length, 12288):
            write(base64.b64encode(payload[start:start + 12288]))
        write(end)
        self.bytes += total
        self.run.bytes += total
        self.lines += 1
        return None

    def _in_bounds(self, t):
        lo, hi = self.config["timestep_min"], self.config["timestep_max"]
        return ((lo is None and hi is None) if t is None else
                (lo is None or lo <= t) and (hi is None or t <= hi))

    def step(self, timestep, noise):
        self.timestep = timestep if timestep is not None and math.isfinite(timestep) else None
        self.noise = noise if noise is not None and math.isfinite(noise) else None
        self.steps += 1
        if self._in_bounds(self.timestep):
            reason = self._write({"kind": "step", "step_index": self.steps - 1,
                                  "timestep": self.timestep, "noise_level": self.noise})
            if reason:
                self.skipped["step_" + reason] += 1

    def selected(self, path, stream, timed):
        return (self._in_bounds(self.timestep if timed else None)
                and any(fnmatchcase(path, p) for p in self.config["module"])
                and any(fnmatchcase(stream, p) for p in self.config["stream"]))

    def _omit(self, reason, record):
        self.skipped[reason] += 1
        # While space remains, retain the exact site and shape even when its values do not fit.
        row = {k: record[k] for k in ("module", "block", "stream", "step_index", "timestep", "noise_level",
                                      "selected_call_index", "source_shape", "shape", "dtype", "device", "mode")}
        self._write({"kind": "omission", "reason": reason, **row})

    def record(self, path, block, stream, original, value, timed, layout, vector, delta):
        import torch
        from .full_statistics import float_statistics

        self.selected_calls += 1
        capacity, reason = self._capacity()
        if capacity < 2:
            self.skipped[reason] += 1
            return
        channel_axis = self.config["channel_axis"]
        if channel_axis is None:
            axis = 1 if value.ndim in (4, 5) else max(0, value.ndim - 1)
        elif not value.ndim or not -value.ndim <= channel_axis < value.ndim:
            self.skipped["channel_axis_out_of_range"] += 1
            return
        else:
            axis = channel_axis % value.ndim
        channels = self.config["channel"]
        if channels and (not value.ndim or channels[-1] >= value.shape[axis]):
            self.skipped["channel_index_out_of_range"] += 1
            return
        mode = self.config["mode"]
        if mode == "positions" and not value.ndim:
            self.skipped["scalar_has_no_position_or_channel_axis"] += 1
            return
        shape = list(value.shape)
        if channels:
            shape[axis] = len(channels)
        record = {
            "kind": "activation", "module": path, "block": block, "stream": stream,
            "step_index": self.steps - 1 if timed and self.steps else None,
            "timestep": self.timestep if timed else None, "noise_level": self.noise if timed else None,
            "selected_call_index": self.selected_calls - 1, "source_shape": list(original.shape),
            "source_stride": list(original.stride()), "shape": list(value.shape), "dtype": str(value.dtype),
            "device": str(value.device), "scope": "cfg_conditioned" if delta is not None else "whole_output",
            "channel_axis": axis if value.ndim else None, "channel_axis_source": (
                "user" if channel_axis is not None else "directional_grid_convention"),
            "mode": mode, "directional_layout": layout, "directional": _finite_vector(vector),
            "cfg_delta": _finite_vector(delta),
        }
        # Include metadata in the budget. Stop before copying an oversized or noncontiguous tensor.
        if len(_compact(record)) >= capacity:
            self._omit(reason, record)
            return
        limit = math.prod(shape)
        # Conservative per-element allowance for an indexed result and int64 indices,
        # float64 reduction temporaries, position reductions and a host payload copy.
        # Only one selected call is live at a time. The model's existing output and the
        # ordinary directional grid are already present before the detail observer runs.
        work_limit = capacity // 64
        workspace_reason = reason.replace("_byte_budget", "_workspace_budget")
        if not work_limit or (mode == "exact" and limit > work_limit):
            self._omit(workspace_reason, record)
            return
        if mode == "exact":
            if 4 * ((limit * value.element_size() + 2) // 3) > capacity:
                self._omit(reason, record)
                return
        else:
            limit = min(self.config["grid_values"], work_limit, limit)
        while True:
            strides = _grid(shape, limit)
            slices = [slice(None, None, stride) for stride in strides]
            chosen = None
            if channels:
                chosen = channels[::strides[axis]]
                slices[axis] = slice(None)
            grid = value.detach()[tuple(slices)]
            if chosen is not None:
                grid = grid.index_select(axis, torch.tensor(chosen, device=value.device, dtype=torch.long))
            exact = grid.numel() == value.numel()
            cut = []
            if channels and len(channels) != value.shape[axis]:
                cut.append("channel_selection")
            if any(s > 1 for s in strides):
                cut.append("deterministic_grid")
            if any(s > 1 for s in strides) and limit < min(math.prod(shape), self.config["grid_values"]):
                cut.append(workspace_reason if limit == work_limit else reason)
            mean, rms, minimum, maximum, nonfinite = float_statistics(grid).tolist()
            record.update(strides=strides, channel_indices=chosen,
                          source_elements=value.numel(), measured_elements=grid.numel(),
                          grid_shape=list(grid.shape), exact_statistics=exact, truncation=cut,
                          mean=mean if math.isfinite(mean) else None, rms=rms if math.isfinite(rms) else None,
                          minimum=minimum if math.isfinite(minimum) else None,
                          maximum=maximum if math.isfinite(maximum) else None, nonfinite=int(nonfinite))
            array = None
            if mode != "summary":
                array = grid
                if mode == "positions":
                    array = _position_statistics(grid, axis)
                record.update(payload_dtype=str(array.dtype), payload_shape=list(array.shape),
                              payload_endianness=sys.byteorder, payload_encoding="base64",
                              payload_kind="channel_mean_rms" if mode == "positions" else "values")
                payload_bytes = array.numel() * array.element_size()
                # The JSON framing overhead is eleven bytes for the final data field and newline.
                needed = len(_compact(record)) + 4 * ((payload_bytes + 2) // 3) + 11
                if needed > capacity:
                    if mode == "exact" or grid.numel() == 1:
                        self._omit(reason, record)
                        return
                    limit = max(1, grid.numel() // 2)
                    continue
                array = array.to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy()
            failed = self._write(record, memoryview(array) if array is not None else None)
            if failed:
                self._omit(failed, record)
            else:
                self.records += 1
            return


def artifact_path(capture, root):
    from .records import file_hash

    artifact = capture.get("artifact")
    if artifact is None:
        return None
    root = Path(root).resolve()
    path = (root / artifact["path"]).resolve()
    if (not path.is_relative_to(root) or not path.is_file()
            or path.stat().st_size != artifact["bytes"] or file_hash(path) != artifact["sha256"]):
        raise ValueError("selected activation artifact is missing, outside the trace directory, or differs from its digest")
    return path
