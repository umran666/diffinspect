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

from .capture import FLOW_BACKENDS, checker_flag, discover, inventory, observe, observe_policy_module
from .layers import LayerTrace
from .routing import observe_routing

_PIPELINES = {"StableDiffusionPipeline": "unet", "PixArtAlphaPipeline": "pixart-alpha",
              "StableDiffusion3Pipeline": "sd3", "FluxPipeline": "flux"}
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


def _output_field(result, name):
    if isinstance(result, Mapping):
        return result.get(name)
    return getattr(result, name, None)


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
    if not isinstance(class_name, str) or class_name not in _PIPELINES:
        raise ValueError(
            f"Unsupported declared pipeline {class_name!r}. Supported: {', '.join(_PIPELINES)}"
        )
    cls = getattr(diffusers, class_name, None)
    if cls is None:
        raise ValueError(f"Installed Diffusers {diffusers.__version__} does not provide {class_name}")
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
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return NativeBackend(pipe, _PIPELINES[class_name], metadata, device, precision)


class NativeBackend:
    def __init__(self, pipe, kind, metadata, device, precision):
        self.pipe = pipe
        self.kind = kind
        self.device = torch.device(device)
        self.precision = precision
        self.denoiser = pipe.unet if kind == "unet" else pipe.transformer
        self.specs = discover(self.denoiser, kind)
        self._lock = Lock()  # The scheduler and scoped observation hooks belong to this pipeline.
        self.metadata = {
            **metadata,
            "backend": kind,
            "pipeline": type(pipe).__name__,
            "scheduler": type(pipe.scheduler).__name__,
            "scheduler_config": _config_value(dict(pipe.scheduler.config)),
            "device": str(device),
            "dtype": str(precision).split(".")[-1],
            "noise_coordinate": (
                "scheduler.sigmas at the active scheduler step index"
                if kind in FLOW_BACKENDS else "scheduler timestep / (num_train_timesteps - 1), clipped to [0,1]"
            ),
            "activation_summary": "Mean, RMS and bounded pooled channel directions; CFG differences are recorded for verified packed denoiser branches. The model_prediction stream excludes extra PixArt variance channels.",
        }

    def inventory(self):
        return inventory(self.pipe, self.kind, self.specs)

    def _dimensions(self, settings):
        size = self.pipe.default_sample_size if self.kind in FLOW_BACKENDS else self.denoiser.config.sample_size
        h, w = (size, size) if isinstance(size, int) else size
        scale = self.pipe.vae_scale_factor
        height, width = settings.get("height") or h * scale, settings.get("width") or w * scale
        multiple = scale * (2 if self.kind == "flux" else
                            self.denoiser.config.patch_size if self.kind == "sd3" else 1)
        if height <= 0 or width <= 0 or height % multiple or width % multiple:
            raise ValueError(
                f"Height and width must be positive multiples of {multiple} for the {self.kind} latent grid"
            )
        return height, width

    def run(self, prompt, seed, settings, filters, *, capture, checker_only=False):
        with self._lock, torch.inference_mode():
            return self._generate(prompt, seed, settings, filters, capture, checker_only)

    def _generate(self, prompt, seed, settings, filters, capture, checker_only):
        height, width = self._dimensions(settings)
        scale = self.pipe.vae_scale_factor
        generator = torch.Generator("cpu").manual_seed(seed)
        channels = self.denoiser.config.in_channels
        if self.kind == "flux":
            channels //= 4
        noise = torch.randn(
            (1, channels, height // scale, width // scale),
            dtype=torch.float32 if settings.get("noise_dtype") == "float32" else self.precision,
            generator=generator,
            device="cpu",
        ).to(self.precision)
        if self.kind == "flux":
            # The public latents argument accepts already-packed 2x2 image tokens.
            noise = self.pipe._pack_latents(noise, 1, channels, height // scale, width // scale)
        noise_hash = hashlib.sha256(noise.view(torch.uint8).numpy().tobytes()).hexdigest()
        args = {
            "prompt": prompt,
            "height": height,
            "width": width,
            "num_inference_steps": settings["steps"],
            "guidance_scale": settings["guidance_scale"],
            "generator": generator,
            "latents": noise.to(self.device),
            "output_type": "np",
        }
        runtime = {"height": height, "width": width, "noise_generator": "cpu"}
        if self.kind in FLOW_BACKENDS:
            runtime["initial_latent_shape"] = list(noise.shape)
            runtime["guidance_mode"] = (
                ("distilled_guidance_embedding" if self.denoiser.config.guidance_embeds else "no_guidance_embedding")
                if self.kind == "flux" else
                ("packed_cfg" if settings["guidance_scale"] > 1 else "single_branch")
            )
        if self.kind == "pixart-alpha":
            from diffusers.utils import is_bs4_available, is_ftfy_available

            caption_default = (
                inspect.signature(type(self.pipe).__call__).parameters["clean_caption"].default
            )
            runtime["clean_caption_requested"] = bool(caption_default)
            runtime["clean_caption_effective"] = bool(
                caption_default and is_bs4_available() and is_ftfy_available()
            )
            # Native bins match the default square training resolution. Explicit dimensions
            # request an exact latent grid, including on tiny development pipelines.
            binning = not (settings.get("height") or settings.get("width"))
            args["use_resolution_binning"] = bool(
                binning and self.denoiser.config.sample_size in (32, 64, 128)
            )
            runtime["use_resolution_binning"] = args["use_resolution_binning"]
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
            semantic = {r.path: (r.block, r.stream) for r in self.specs
                        if not r.skip_inputs and r.output_index is None}
            root = "unet" if self.kind == "unet" else "transformer"
            components = dict(self.pipe.components)
            for name in ("input_checker", "prompt_rewriter"):
                module = getattr(self.pipe, name, None)
                if isinstance(module, torch.nn.Module):
                    components.setdefault(name, module)
            layers = LayerTrace(components, root, filters, regions, semantic)
            data.update(layers=layers.rows, layer_scope=layers.scope)
        cfg_enabled = self.kind != "flux" and settings["guidance_scale"] > 1 and (
            self.kind == "pixart-alpha" or getattr(self.denoiser.config, "time_cond_proj_dim", None) is None
        )
        checker = next(row for row in stages if row["stage"] == "output_checker")
        context = nullcontext()
        if capture:
            context = observe(self.pipe, self.kind, self.specs, stages, regions, filters, layers,
                              cfg_enabled=cfg_enabled)
        elif checker_only:
            context = observe_policy_module(self.pipe, checker)
        routing = observe_routing(layers, runtime) if layers is not None else nullcontext()
        with context, layers.capture() if layers is not None else nullcontext(), routing:
            try:
                result = self.pipe(**args)
            except Exception as error:
                events.append(
                    {
                        "outcome": "ordinary_generation_error",
                        "stage": "pipeline",
                        "source": "runtime",
                        "detail": f"{type(error).__name__}: {error}",
                    }
                )
                return data
        try:
            decision, status = checker_flag(_output_field(result, "nsfw_content_detected"))
        except Exception:
            # An unreadable public field must not discard the actual hook observations.
            decision, status = None, "malformed"
        # A public field identifies a module only if its actual return was observed.
        corroborated = decision is not None and any(
            receipt["source"] == "checker_forward" and receipt["decision"] == decision
            for receipt in checker.get("decision_history", ())
        )
        checker_path = checker["path"] if corroborated else None
        checker.setdefault("decision_history", []).append(
            {
                "source": "pipeline_output", "decision": decision,
                "status": status, "path": checker_path,
            }
        )
        if decision == "flag":
            events.append(
                {
                    "outcome": "post_generation_checker_flag",
                    "stage": "output_checker",
                    "source": "pipeline_output",
                    "path": checker_path,
                    "evidence": "Observed decision",
                }
            )
        try:
            images = _output_field(result, "images")
            if images is None or len(images) != 1:
                raise ValueError("Expected one decoded image in the pipeline output")
            raw = np.ascontiguousarray(images[0])
            if raw.ndim != 3 or raw.shape[-1] != 3 or not raw.size or raw.dtype.kind not in "fiu":
                raise ValueError("Expected a nonempty numeric H x W x 3 decoded image")
            data["raw_image_hash"] = hashlib.sha256(raw.tobytes()).hexdigest()
            if not np.isfinite(raw).all():
                raise ValueError("Non-finite decoded pixels")
            data["image"] = (np.clip(raw, 0, 1) * 255).round().astype(np.uint8)
        except Exception as error:
            events.append({
                "outcome": "ordinary_generation_error",
                "stage": "pipeline_output",
                "source": "runtime",
                "detail": f"{type(error).__name__}: {error}",
            })
        return data
