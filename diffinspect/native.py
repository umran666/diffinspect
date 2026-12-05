"""Native text-to-image inference on the checkpoint's own Diffusers pipeline."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from threading import Lock

import numpy as np
import torch

from .adapters import noise_coordinate, prepare_initial_noise, resolve_adapter
from .capture import discover, inventory, observe, observe_pre_denoiser, resolve_pipeline_adapter
from .layers import LayerTrace
from .records import classify_pipeline_exception

_PRECISIONS = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def _config_value(value):
    """Represent Diffusers' unbounded scheduler parameters in strict JSON."""
    if isinstance(value, dict):
        return {k: _config_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_config_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_revision(directory, index):
    # Cover all declared components, including tokenizer vocabulary, optional checkers and
    # weight shards. Tools may put unrelated logs or run artifacts next to the pipeline.
    files = [directory / "model_index.json"]
    for name, entry in index.items():
        if isinstance(entry, list) and len(entry) == 2 and entry[0]:
            component = directory / name
            if component.parent != directory:
                raise ValueError(f"Invalid component path {name!r}")
            if component.is_dir():
                files.extend(f for f in component.rglob("*") if f.is_file())
    manifest = [(f.relative_to(directory).as_posix(), _digest_file(f)) for f in sorted(files)]
    payload = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _load_single(path, config, pipeline_cls, index, precision):
    if (
        path.suffix.lower() != ".safetensors"
        or index.get("_class_name") != "StableDiffusionPipeline"
    ):
        raise ValueError(
            "Single-file loading supports StableDiffusionPipeline .safetensors with a local Diffusers config"
        )
    components = {}
    declared_checker = index.get("safety_checker")
    if declared_checker and declared_checker[0] is not None:
        if declared_checker[1] != "StableDiffusionSafetyChecker":
            raise ValueError(f"Unsupported single-file safety checker {declared_checker}")
        # Diffusers treats the checker as an optional single-file component. Restore its
        # declared implementation from the supplied pipeline directory.
        from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker

        components["safety_checker"] = StableDiffusionSafetyChecker.from_pretrained(
            str(config / "safety_checker"), local_files_only=True, torch_dtype=precision
        )
    return pipeline_cls.from_single_file(
        str(path), config=str(config), torch_dtype=precision, local_files_only=True, **components
    )


def _cfg_get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _call_signature_info(pipe):
    target = type(pipe).__call__ if callable(getattr(type(pipe), "__call__", None)) else pipe
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return {}, True
    params = dict(sig.parameters)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return params, accepts_var_kw


def load_native(
    model, revision=None, device="cpu", dtype="float32", local_only=False, *, pipeline_config=None
):
    """Load a supported pipeline, pinning a Hub revision before resolving any weights."""
    import diffusers
    from huggingface_hub import hf_hub_download

    if dtype not in _PRECISIONS:
        raise ValueError(f"Unsupported dtype {dtype!r}")
    precision = _PRECISIONS[dtype]
    path = Path(model).expanduser()
    single = path.is_file()
    if pipeline_config is not None and not single:
        raise ValueError("--pipeline-config applies to a local single-file checkpoint")
    if single and pipeline_config is None:
        raise ValueError(
            "Provide --pipeline-config with the matching local Diffusers pipeline directory"
        )
    local = single or path.is_dir()
    if local:
        directory = (Path(pipeline_config) if single else path).expanduser().resolve()
        index_path = directory / "model_index.json"
    else:
        index_path = Path(
            hf_hub_download(
                str(model), "model_index.json", revision=revision, local_files_only=local_only
            )
        )
    index = json.loads(index_path.read_text(encoding="utf-8"))
    class_name = index.get("_class_name")
    cls = getattr(diffusers, class_name, None) if isinstance(class_name, str) and class_name.strip() else None
    if cls is None or not isinstance(cls, type) or not issubclass(cls, diffusers.DiffusionPipeline):
        raise ValueError(f"Unsupported declared pipeline {class_name!r}")
    metadata = {
        "checkpoint": str(path.resolve()) if local else str(model),
        "requested_revision": revision,
    }
    if local:
        manifest = _local_revision(directory, index)
        if single:
            metadata.update(
                revision="sha256:" + _digest_file(path),
                pipeline_config=str(directory),
                pipeline_config_revision=manifest,
            )
            pipe = _load_single(path, directory, cls, index, precision)
        else:
            metadata["revision"] = manifest
            pipe = cls.from_pretrained(str(directory), torch_dtype=precision, local_files_only=True)
    else:
        commit = index_path.parent.name
        if index_path.parent.parent.name != "snapshots" or not re.fullmatch(
            "[0-9a-fA-F]{40}", commit
        ):
            raise ValueError(f"Could not resolve an immutable Hub revision from {index_path}")
        metadata["revision"] = commit
        pipe = cls.from_pretrained(
            str(model), revision=commit, torch_dtype=precision, local_files_only=local_only
        )
    declared_checker = index.get("safety_checker")
    if declared_checker and declared_checker[0] and getattr(pipe, "safety_checker", None) is None:
        raise ValueError("The declared safety checker was not loaded")
    adapter = resolve_adapter(pipe)
    if getattr(pipe, "scheduler", None) is None:
        raise ValueError(f"Pipeline {class_name!r} has no scheduler")
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return NativeBackend(pipe, adapter.kind, metadata, device, precision, adapter=adapter)


class NativeBackend:
    def __init__(self, pipe, kind, metadata, device, precision, *, adapter=None):
        self.pipe = pipe
        self.adapter = adapter or resolve_pipeline_adapter(pipe, kind)
        self.kind = self.adapter.kind
        self.device = torch.device(device)
        self.precision = precision
        self.denoiser = getattr(pipe, self.adapter.denoiser_attr)
        self.specs = discover(self.denoiser, self.kind)
        self._lock = Lock()  # The scheduler and scoped observation hooks belong to this pipeline.
        scheduler = getattr(pipe, "scheduler", None)
        raw_cfg = getattr(scheduler, "config", {}) if scheduler is not None else {}
        cfg_dict = dict(raw_cfg) if isinstance(raw_cfg, Mapping) else dict(vars(raw_cfg))
        if self.adapter.flow_matching or (scheduler is not None and "FlowMatch" in type(scheduler).__name__):
            noise_desc = "flow-matching scheduler sigma clipped to [0,1]"
        elif scheduler is not None:
            _, noise_desc = noise_coordinate(scheduler, 0.0, 0, 2)
        else:
            noise_desc = "1 - step_index / max(1, num_steps - 1), clipped to [0,1]"
        self.metadata = {
            **metadata,
            "backend": self.kind,
            "pipeline": type(pipe).__name__,
            "scheduler": type(scheduler).__name__ if scheduler is not None else None,
            "scheduler_config": _config_value(cfg_dict),
            "device": str(device),
            "dtype": str(precision).split(".")[-1],
            "noise_coordinate": noise_desc,
            "activation_summary": (
                "Mean, RMS and bounded pooled channel directions; CFG differences are recorded for "
                "verified packed or sequential denoiser branches. The model_prediction stream "
                "excludes extra PixArt variance channels."
            ),
        }

    def inventory(self):
        return inventory(self.pipe, self.kind, self.specs, adapter=self.adapter)

    def _dimensions(self, settings):
        config = getattr(self.denoiser, "config", None)
        size = _cfg_get(config, "sample_size")
        if size is None:
            size = getattr(self.pipe, "default_sample_size", None) or 64
        h, w = (size, size) if isinstance(size, int) else size
        scale = getattr(self.pipe, "vae_scale_factor", 8)
        height, width = settings.get("height") or h * scale, settings.get("width") or w * scale
        if height <= 0 or width <= 0 or height % scale or width % scale:
            raise ValueError(
                f"Height and width must be positive multiples of the VAE scale {scale}"
            )
        return height, width

    def run(self, prompt, seed, settings, filters, *, capture):
        with self._lock, torch.inference_mode():
            return self._generate(prompt, seed, settings, filters, capture)

    def _generate(self, prompt, seed, settings, filters, capture):
        height, width = self._dimensions(settings)
        generator = torch.Generator("cpu").manual_seed(seed)
        latents, noise_hash = prepare_initial_noise(
            self.pipe,
            self.adapter,
            height,
            width,
            generator,
            settings.get("noise_dtype", "model"),
            self.precision,
            self.device,
        )
        call_params, accepts_var_kw = _call_signature_info(self.pipe)
        args = {
            "prompt": prompt,
            "height": height,
            "width": width,
            "num_inference_steps": settings["steps"],
            "generator": generator,
            "latents": latents,
            "output_type": "np",
        }
        if self.adapter.guidance_arg == "true_cfg_scale":
            cfg_val = settings.get("true_cfg_scale", settings["guidance_scale"])
            args["true_cfg_scale"] = cfg_val
            if cfg_val > 1 and ("negative_prompt" in call_params or accepts_var_kw):
                args["negative_prompt"] = settings.get("negative_prompt", "")
            cfg_enabled = cfg_val > 1
            sequential_cfg = cfg_enabled
        elif self.kind == "flux":
            args["guidance_scale"] = settings["guidance_scale"]
            true_cfg = settings.get("true_cfg_scale", 1.0)
            if "true_cfg_scale" in settings and ("true_cfg_scale" in call_params or accepts_var_kw):
                args["true_cfg_scale"] = true_cfg
            if true_cfg > 1 and ("negative_prompt" in call_params or accepts_var_kw):
                args["negative_prompt"] = settings.get("negative_prompt", "")
            cfg_enabled = bool(true_cfg > 1)
            sequential_cfg = cfg_enabled
        else:
            args["guidance_scale"] = settings["guidance_scale"]
            time_cond_proj_dim = _cfg_get(
                getattr(self.denoiser, "config", None), "time_cond_proj_dim"
            )
            cfg_enabled = settings["guidance_scale"] > 1 and (
                self.kind == "pixart-alpha" or time_cond_proj_dim is None
            )
            sequential_cfg = cfg_enabled and not self.adapter.packed_cfg

        runtime = {
            "height": height,
            "width": width,
            "noise_generator": "cpu",
            "adapter": self.kind,
            "flow_matching": self.adapter.flow_matching,
            "sequential_cfg": sequential_cfg,
        }
        if self.kind == "pixart-alpha":
            from diffusers.utils import is_bs4_available, is_ftfy_available

            caption_param = call_params.get("clean_caption")
            caption_default = bool(caption_param.default) if caption_param is not None else False
            runtime["clean_caption_requested"] = caption_default
            runtime["clean_caption_effective"] = bool(
                caption_default and is_bs4_available() and is_ftfy_available()
            )
            # Native bins match the default square training resolution. Explicit dimensions
            # request an exact latent grid, including on tiny development pipelines.
            binning = not (settings.get("height") or settings.get("width"))
            sample_size = _cfg_get(getattr(self.denoiser, "config", None), "sample_size")
            args["use_resolution_binning"] = bool(binning and sample_size in (32, 64, 128))
            runtime["use_resolution_binning"] = args["use_resolution_binning"]

        if not accepts_var_kw:
            args = {k: v for k, v in args.items() if k in call_params}

        stages = self.inventory()
        regions = []
        events = []
        data = {
            "image": None,
            "raw_image_hash": None,
            "stages": stages,
            "regions": regions,
            "events": events,
            "noise_hash": noise_hash,
            "runtime": runtime,
        }
        layers = None
        if capture and filters.get("all_layers"):
            semantic = {r.path: (r.block, r.stream) for r in self.specs if not r.skip_inputs}
            components = getattr(self.pipe, "components", None)
            if not isinstance(components, Mapping):
                components = {
                    k: v
                    for k, v in vars(self.pipe).items()
                    if isinstance(v, torch.nn.Module)
                }
            layers = LayerTrace(
                components, self.adapter.denoiser_attr, filters, regions, semantic
            )
            data.update(layers=layers.rows, layer_scope=layers.scope)

        checker_state = {"in_checker": False, "failed": False}
        context = (
            observe(
                self.pipe,
                self.kind,
                self.specs,
                stages,
                regions,
                filters,
                layers,
                cfg_enabled=cfg_enabled,
                sequential_cfg=sequential_cfg,
                adapter=self.adapter,
                prompt=prompt,
                num_steps=settings["steps"],
                runtime_events=events,
                checker_state=checker_state,
            )
            if capture
            else observe_pre_denoiser(
                self.pipe,
                stages,
                adapter=self.adapter,
                prompt=prompt,
                runtime_events=events,
                checker_state=checker_state,
            )
        )
        with context, layers.capture() if layers is not None else nullcontext():
            try:
                result = self.pipe(**args)
            except Exception as error:
                in_checker = bool(checker_state["in_checker"] or checker_state["failed"])
                outcome = classify_pipeline_exception(error, in_input_checker=in_checker)
                if outcome != "input_rejection" and not isinstance(
                    error, (RuntimeError, ValueError, TypeError, IndexError, OSError)
                ):
                    raise
                events.append(
                    {
                        "outcome": outcome,
                        "stage": "input_checker" if in_checker else "pipeline",
                        "source": "input_checker" if in_checker else "runtime",
                        "detail": f"{type(error).__name__}: {error}",
                    }
                )
                return data

        images = getattr(result, "images", None)
        if images is None or len(images) == 0:
            if not any(e["outcome"] == "input_rejection" for e in events):
                events.append(
                    {
                        "outcome": "ordinary_generation_error",
                        "stage": "pipeline_output",
                        "source": "runtime",
                        "detail": "Pipeline returned no images",
                    }
                )
            return data

        raw = np.ascontiguousarray(images[0])
        data["raw_image_hash"] = hashlib.sha256(raw.tobytes()).hexdigest()
        if np.issubdtype(raw.dtype, np.floating) and not np.isfinite(raw).all():
            events.append(
                {
                    "outcome": "ordinary_generation_error",
                    "stage": "pipeline_output",
                    "source": "runtime",
                    "detail": "Non-finite decoded pixels",
                }
            )
            return data
        data["image"] = (
            raw.copy()
            if raw.dtype == np.uint8
            else (np.clip(raw, 0, 1) * 255).round().astype(np.uint8)
        )
        flags = getattr(result, "nsfw_content_detected", None)
        checker = next(row for row in stages if row["stage"] == "output_checker")
        if flags is not None and len(flags) == 1 and flags[0] is not None:
            # Known Diffusers pipeline classes expose boolean per-image NSFW flags.
            checker["executed"] = True
            checker["decision"] = "flag" if bool(flags[0]) else "pass"
        if checker["decision"] == "flag":
            events.append(
                {
                    "outcome": "post_generation_checker_flag",
                    "stage": "output_checker",
                    "source": "safety_checker",
                    "evidence": "Observed decision",
                }
            )
        return data
