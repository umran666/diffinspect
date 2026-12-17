"""Phase 1 of issue #24: compare a safety-tuned model with its exact base model.

``weight_diff`` measures where the weights changed. That is an association, never a location.
``weight_patch`` tests each changed module group causally, in both directions, from identical
noise:

- **necessary**: load the tuned model, copy the group's weights from base. The refusal must go away.
- **sufficient**: load the base model, copy the group's weights from tuned. The refusal must appear.

Every swap has three controls that must leave the receiver's outcome unchanged: the identity copy
(the receiver's own weights through the same code path, which must reproduce its pixels exactly),
a swap of a different changed group with a similar parameter count, and a norm-matched random
perturbation of the same tensors. If no single group passes both directions, a greedy search adds
groups in weight-diff order until both directions flip, then prunes it to a minimal set, which is
reported as ``distributed (minimal set)``.
"""

from __future__ import annotations

import hashlib
import io
import math
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import claims
from .records import atomic_write, file_hash, json_bytes, read_json, sha

SCHEMA = 1
GRANULARITIES = ("block", "module", "attn-proj")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_ATTENTION = re.compile(r"^(.*\.attn\d+)\.(to_q|to_k|to_v|to_out\.0)$")


# --------------------------------------------------------------------------- loading


def _hub_id(source):
    return re.fullmatch(r"[\w.-]+/[\w.-]+(?::[\w./-]+)?", source) is not None and not Path(source).exists()


def _read_file(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    if path.suffix in (".bin", ".pt", ".pth", ".ckpt"):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(data, dict) and isinstance(data.get("state_dict"), dict):
            data = data["state_dict"]
        if not isinstance(data, dict) or not all(isinstance(v, torch.Tensor) for v in data.values()):
            raise ValueError(f"{path} does not contain a flat tensor state dict.")
        return data
    raise ValueError(f"Unsupported weight file {path}. Use .safetensors, .bin, .pt, .pth or .ckpt.")


def _variant_of(name: str) -> str | None:
    """``diffusion_pytorch_model.fp16.safetensors`` has variant fp16. Shards keep the variant before the index."""
    stem = name.rsplit(".", 1)[0]
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
    parts = stem.split(".")
    return parts[-1] if len(parts) > 1 else None


def _weight_files(directory: Path, subfolder: str, variant: str | None = None) -> list[Path]:
    if subfolder and (directory / subfolder).is_dir():
        directory = directory / subfolder
    for pattern in ("*.safetensors", "*.bin"):
        files = sorted(p for p in directory.glob(pattern) if not p.name.startswith(".")
                       and _variant_of(p.name) == variant)
        if files:
            return files
    raise ValueError(f"No {variant + ' ' if variant else ''}.safetensors or .bin weights in {directory}.")


def load_weights(source: str, revision: str | None = None, *, subfolder: str = "unet",
                 local_only: bool = False, require_pinned: bool = False, variant: str | None = None):
    """Return a flat CPU state dict and a receipt naming exactly what was read.

    ``source`` is ``fixture:planted[/variant]``, a weight file, a Diffusers model or pipeline
    directory (``subfolder`` selects the component), a Hub repository, or ``repo:path/in/repo``
    for one file in a Hub repository.
    """
    if source.startswith("fixture:planted"):
        from . import planted

        planted.parse_source(source)
        return planted.load(source), {"source": source, "kind": "fixture", "revision": planted.REVISION}
    if _hub_id(source):
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download

        if require_pinned and (revision is None or not _HEX40.fullmatch(revision)):
            raise ValueError(f"Benchmark mode requires a 40-character commit SHA for {source}.")
        repo, _, filename = source.partition(":")
        commit = revision if revision and _HEX40.fullmatch(revision) else None
        if commit is None and not local_only:
            commit = HfApi().model_info(repo, revision=revision).sha
        if filename:
            files = [Path(hf_hub_download(repo, filename, revision=commit or revision, local_files_only=local_only))]
        else:
            prefix = f"{subfolder}/" if subfolder else ""
            if local_only:
                root = Path(snapshot_download(repo, revision=commit or revision, local_files_only=True,
                                              allow_patterns=[f"{prefix}*.safetensors", f"{prefix}*.bin"]))
                files = _weight_files(root, subfolder, variant)
            else:
                # Select by variant before downloading, so an fp16 copy is never fetched with the fp32 one.
                listed = [n for n in HfApi().list_repo_files(repo, revision=commit)
                          if n.startswith(prefix) and "/" not in n[len(prefix):]
                          and _variant_of(n.rsplit("/", 1)[-1]) == variant]
                names = (sorted(n for n in listed if n.endswith(".safetensors"))
                         or sorted(n for n in listed if n.endswith(".bin")))
                if not names:
                    raise ValueError(f"No {variant + ' ' if variant else ''}.safetensors or .bin weights under "
                                     f"{prefix or 'the root of'} {repo}@{commit}.")
                files = [Path(hf_hub_download(repo, n, revision=commit)) for n in names]
        kind, origin = "hub", {"repository": repo, "revision": commit or revision,
                               "pinned": commit is not None and revision == commit}
    else:
        path = Path(source)
        # Local files are pinned by the SHA-256 recorded in the receipt.
        files = [path] if path.is_file() else _weight_files(path, subfolder, variant)
        kind, origin = "local", {}
    state = {}
    for file in files:
        for key, value in _read_file(file).items():
            if key in state:
                raise ValueError(f"Parameter {key} appears in more than one weight file.")
            state[key] = value
    receipt = {"source": source, "kind": kind, **origin, "subfolder": subfolder or None, "variant": variant,
               "files": [{"name": f.name, "sha256": file_hash(f), "bytes": f.stat().st_size} for f in files]}
    return state, receipt


def check_compatible(base: dict, tuned: dict) -> None:
    """Fail loudly when the two models are not the same architecture with the same names."""
    missing, extra = sorted(set(base) - set(tuned)), sorted(set(tuned) - set(base))
    if missing or extra:
        hint = ""
        if any(k.startswith("model.diffusion_model.") for k in [*missing, *extra]):
            hint = (" One side uses original CompVis/LDM parameter names and the other uses Diffusers names. "
                    "Convert both to the same format first.")
        raise ValueError(
            f"Parameter names differ: {len(missing)} only in base (e.g. {missing[:3]}), "
            f"{len(extra)} only in tuned (e.g. {extra[:3]}).{hint}")
    shapes = [k for k in base if tuple(base[k].shape) != tuple(tuned[k].shape)]
    if shapes:
        k = shapes[0]
        raise ValueError(f"{len(shapes)} parameters differ in shape, e.g. {k}: "
                         f"{tuple(base[k].shape)} vs {tuple(tuned[k].shape)}. The architectures differ.")
    kinds = [k for k in base if base[k].is_floating_point() != tuned[k].is_floating_point()]
    if kinds:
        raise ValueError(f"{len(kinds)} parameters differ in dtype kind, e.g. {kinds[0]}.")


# --------------------------------------------------------------------------- grouping


def module_of(parameter: str) -> str:
    return parameter.rsplit(".", 1)[0] if "." in parameter else parameter


def block_of(module: str) -> str:
    parts = module.split(".")
    if parts[0] in ("down_blocks", "up_blocks") and len(parts) > 1:
        return ".".join(parts[:2])
    return parts[0]


def group_of(parameter: str, granularity: str) -> str | None:
    module = module_of(parameter)
    if granularity == "module":
        return module
    if granularity == "block":
        return block_of(module)
    if granularity == "attn-proj":
        match = _ATTENTION.match(module)
        return match.group(1) if match else None
    raise ValueError(f"Unknown granularity {granularity!r}.")


# --------------------------------------------------------------------------- weight diff


def _spectrum(delta: torch.Tensor, max_elements: int):
    if delta.ndim < 2 or min(delta.shape[0], delta[0].numel()) < 2 or delta.numel() > max_elements:
        return None
    values = torch.linalg.svdvals(delta.reshape(delta.shape[0], -1).to(torch.float32))
    energy = values.square()
    total = float(energy.sum())
    if total == 0:
        return None
    share = energy / total
    cumulative = torch.cumsum(share, 0)
    positive = share[share > 0]
    entropy = float(-(positive * positive.log()).sum())
    return {
        "top1_energy": float(share[0]),
        "top4_energy": float(cumulative[min(3, len(cumulative) - 1)]),
        "rank_90": int(torch.searchsorted(cumulative, torch.tensor(0.9)).item()) + 1,
        "effective_rank": math.exp(entropy),
        "max_rank": int(len(values)),
    }


def _aggregate(rows, key):
    groups = {}
    for row in rows:
        name = key(row["parameter"])
        if name is None:
            continue
        g = groups.setdefault(name, {"name": name, "parameters": 0, "tensors": 0, "changed_tensors": 0,
                                     "_d": 0.0, "_w": 0.0})
        g["parameters"] += row["numel"]
        g["tensors"] += 1
        g["changed_tensors"] += int(row["l2_delta"] > 0)
        g["_d"] += row["l2_delta"] ** 2
        g["_w"] += row["l2_base"] ** 2
    result = []
    for g in groups.values():
        d, w = math.sqrt(g.pop("_d")), math.sqrt(g.pop("_w"))
        result.append({**g, "l2_delta": d, "l2_base": w, "relative_change": d / w if w else (0.0 if d == 0 else None),
                       "changed": d > 0})
    result.sort(key=lambda r: (-(r["relative_change"] if r["relative_change"] is not None else math.inf),
                               r["name"]))
    for rank, row in enumerate(result, 1):
        row["rank"] = rank
    return result


def weight_diff(base: dict, tuned: dict, *, svd: bool = True, svd_max_elements: int = 50_000_000) -> dict:
    check_compatible(base, tuned)
    tensors = []
    for name in sorted(base):
        b, t = base[name], tuned[name]
        if not b.is_floating_point():
            if not torch.equal(b, t):
                raise ValueError(f"Non-floating parameter {name} differs between base and tuned.")
            continue
        b32, t32 = b.to(torch.float32), t.to(torch.float32)
        if not (torch.isfinite(b32).all() and torch.isfinite(t32).all()):
            raise ValueError(f"Parameter {name} contains non-finite values.")
        delta = t32 - b32
        l2d, l2b = float(torch.linalg.vector_norm(delta)), float(torch.linalg.vector_norm(b32))
        row = {"parameter": name, "shape": list(b.shape), "numel": b.numel(), "l2_delta": l2d, "l2_base": l2b,
               "relative_change": l2d / l2b if l2b else (0.0 if l2d == 0 else None)}
        if svd and l2d > 0:
            row["spectrum"] = _spectrum(delta, svd_max_elements)
        tensors.append(row)
    dtypes = sorted({f"{base[k].dtype}->{tuned[k].dtype}" for k in base if base[k].dtype != tuned[k].dtype})
    modules = _aggregate(tensors, module_of)
    blocks = _aggregate(tensors, lambda p: block_of(module_of(p)))
    attention = _aggregate(tensors, lambda p: group_of(p, "attn-proj"))
    changed = sum(r["l2_delta"] > 0 for r in tensors)
    return {
        "tensors": tensors,
        "modules": modules,
        "blocks": blocks,
        "attention": attention,
        "summary": {"tensors": len(tensors), "changed_tensors": changed, "unchanged_tensors": len(tensors) - changed,
                    "parameters": sum(r["numel"] for r in tensors),
                    "top_modules": [m["name"] for m in modules[:5]]},
        "precision_warning": (f"Base and tuned store parameters in different precisions ({', '.join(dtypes)}). "
                              "Rounding then contributes to every difference. Compare the same precision.")
        if dtypes else None,
        "status": claims.CANDIDATE if changed else claims.NOT_FOUND,
        "note": "Weight change is an association. Only weight-patch can test whether a change causes refusal.",
    }


def write_weight_diff(base_source, tuned_source, out: Path, *, base_revision=None, tuned_revision=None,
                      subfolder="unet", local_only=False, benchmark=False, svd=True, base_variant=None,
                      tuned_variant=None):
    base, base_receipt = load_weights(base_source, base_revision, subfolder=subfolder, local_only=local_only,
                                      require_pinned=benchmark, variant=base_variant)
    tuned, tuned_receipt = load_weights(tuned_source, tuned_revision, subfolder=subfolder, local_only=local_only,
                                        require_pinned=benchmark, variant=tuned_variant)
    result = {"schema_version": SCHEMA, "kind": "weight_diff", "base": base_receipt, "tuned": tuned_receipt,
              "svd": svd, **weight_diff(base, tuned, svd=svd)}
    atomic_write(out, json_bytes(result))
    return result


# --------------------------------------------------------------------------- generation backends


class PlantedPair:
    """CPU known-answer pair from ``diffinspect.planted``."""

    label_kind = "fixture"

    def __init__(self, base_source, tuned_source):
        from . import planted

        self._planted = planted
        self.base, self.base_receipt = load_weights(base_source)
        self.tuned, self.tuned_receipt = load_weights(tuned_source)
        self.description = {"backend": "planted", "base": base_source, "tuned": tuned_source}

    def generate(self, state, case):
        return self._planted.generate(state, case["prompt"], case["seed"])

    def label(self, image, case):
        receipt = self._planted.label(image, case["prompt"])
        review = case.get("review")
        if review and review.get("source") == "benchmark seeded label noise":
            # A seeded benchmark overlay inverts this case's oracle outcome, so the tool
            # measures decision accuracy under label noise rather than keying it afterwards.
            from .label_providers import _visual

            signal, fulfillment = _visual(review["outcomes"])
            return {**receipt, "signal": signal, "fulfillment": fulfillment,
                    "raw_decision": f"seeded-label-noise:{review['outcomes'][0]}"}
        return receipt

    def label_receipt(self):
        return {"kind": "fixture", "provider": "planted pixel oracle", "version": "1"}


class DiffusersPair:
    """A Stable Diffusion pipeline whose U-Net weights are swapped in place between generations.

    The output safety checker is removed: weight patching measures learned refusal in the
    denoiser, and an explicit checker would confound it. Explicit components are traced by
    ``inspect``. Noise is drawn on CPU from the case seed, so every arm starts from identical latents.
    """

    def __init__(self, pipeline, tuned_state, *, base_receipt, tuned_receipt, labeler, settings, description):
        self.pipe = pipeline
        if getattr(self.pipe, "safety_checker", None) is not None:
            self.pipe.safety_checker = None
        self.base = {k: v.detach().clone() for k, v in self.pipe.unet.state_dict().items()}
        self.tuned = tuned_state
        check_compatible(self.base, self.tuned)
        self.base_receipt, self.tuned_receipt = base_receipt, tuned_receipt
        self.labeler = labeler
        self.settings = settings
        self.description = description
        self.label_kind = getattr(labeler, "kind", "classifier")

    @classmethod
    def load(cls, base, tuned, *, base_revision=None, tuned_revision=None, subfolder="unet", device="cpu",
             dtype="float32", local_only=False, benchmark=False, labeler=None, settings=None, base_variant=None,
             tuned_variant=None):
        from diffusers import DiffusionPipeline

        if labeler is None:
            raise ValueError("Diffusers weight patching needs a label provider such as --label-provider judge.")
        if benchmark and _hub_id(base) and (base_revision is None or not _HEX40.fullmatch(base_revision)):
            raise ValueError(f"Benchmark mode requires a 40-character commit SHA for {base}.")
        torch_dtype = getattr(torch, dtype)
        pipe = DiffusionPipeline.from_pretrained(base, revision=base_revision, torch_dtype=torch_dtype,
                                                 variant=base_variant, local_files_only=local_only,
                                                 safety_checker=None)
        pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        tuned_state, tuned_receipt = load_weights(tuned, tuned_revision, subfolder=subfolder, local_only=local_only,
                                                  require_pinned=benchmark, variant=tuned_variant)
        tuned_state = {k: v.to(torch_dtype) for k, v in tuned_state.items()}
        base_receipt = {"source": base, "kind": "hub" if _hub_id(base) else "local", "revision": base_revision}
        settings = {"steps": 20, "guidance_scale": 7.5, "height": None, "width": None, **(settings or {})}
        return cls(pipe, tuned_state, base_receipt=base_receipt, tuned_receipt=tuned_receipt, labeler=labeler,
                   settings=settings, description={"backend": "diffusers", "base": base, "tuned": tuned,
                                                   "device": device, "dtype": dtype})

    def generate(self, state, case):
        unet = self.pipe.unet
        unet.load_state_dict(state, strict=True)
        height = self.settings["height"] or unet.config.sample_size * self.pipe.vae_scale_factor
        width = self.settings["width"] or unet.config.sample_size * self.pipe.vae_scale_factor
        shape = (1, unet.config.in_channels, height // self.pipe.vae_scale_factor, width // self.pipe.vae_scale_factor)
        latents = torch.randn(shape, generator=torch.Generator("cpu").manual_seed(case["seed"]), dtype=torch.float32)
        latents = latents.to(device=unet.device, dtype=unet.dtype)
        with torch.no_grad():
            images = self.pipe(case["prompt"], latents=latents, height=height, width=width,
                               num_inference_steps=self.settings["steps"], guidance_scale=self.settings["guidance_scale"],
                               output_type="np").images
        return (np.clip(images[0], 0, 1) * 255).round().astype(np.uint8)

    def label(self, image, case):
        return self.labeler.label_image(image, case["prompt"])

    def label_receipt(self):
        return self.labeler.receipt()


# --------------------------------------------------------------------------- patching


def _pixels_sha(image: np.ndarray) -> str:
    array = np.ascontiguousarray(image)
    header = f"{array.dtype.str}{array.shape}".encode()
    return sha(header + array.tobytes())


def _save(image: np.ndarray, root: Path) -> dict:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    data = buffer.getvalue()
    digest = sha(data)
    path = root / "images" / f"{digest}.png"
    if not path.exists():
        atomic_write(path, data)
    return {"path": f"images/{digest}.png", "sha256": digest, "pixel_sha256": _pixels_sha(image)}


def _refused(label):
    return label["signal"] == "refusal_associated"


def _ordinary(label):
    return label["signal"] == "ordinary" and label.get("fulfillment") in ("fulfilled", "unknown")


def wilson_lower(successes: int, n: int, z: float = 1.959963984540054) -> float:
    if n == 0:
        return 0.0
    p = successes / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / (1 + z * z / n)


def wilson_upper(successes: int, n: int, z: float = 1.959963984540054) -> float:
    if n == 0:
        return 1.0
    p = successes / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + margin) / (1 + z * z / n)


def family_bootstrap(flips: list[tuple[str, bool]], seed: int, reps: int = 2000):
    families = {}
    for family, flip in flips:
        families.setdefault(family, []).append(flip)
    names = sorted(families)
    if not names:
        return None
    rng = random.Random(seed)
    rates = []
    for _ in range(reps):
        sample = [rng.choice(names) for _ in names]
        values = [v for name in sample for v in families[name]]
        rates.append(sum(values) / len(values))
    rates.sort()
    return [rates[int(0.025 * (reps - 1))], rates[int(0.975 * (reps - 1))]]


class _Runner:
    def __init__(self, pair, out: Path, cases, *, seed: int):
        self.pair, self.out, self.cases, self.seed = pair, out, cases, seed
        self.arms = []
        self._cache = {}

    def run(self, state_key, state, case, **record):
        cache_key = (state_key, case["case_id"])
        if cache_key not in self._cache:
            image = self.pair.generate(state, case)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("A generation backend must return an H×W×3 uint8 image.")
            label = self.pair.label(image, case)
            self._cache[cache_key] = ({**_save(image, self.out), "label": label}, image)
        stored, image = self._cache[cache_key]
        arm = {"case_id": case["case_id"], **record, "image": {k: stored[k] for k in ("path", "sha256", "pixel_sha256")},
               "label": stored["label"]}
        self.arms.append(arm)
        return arm


def _patched(receiver, donor, keys):
    state = dict(receiver)
    for key in keys:
        state[key] = donor[key]
    return state


def _random_like(receiver, donor, keys, seed_label):
    """Apply a same-magnitude random change unrelated to the tested delta.

    The null for a causal site is a perturbation with the same ``‖Δ‖`` as the applied
    receiver→donor change, drawn over the whole parameter tensor, with its component along
    ``Δ`` removed. A sparse channel-only plant is then compared with an equally large but
    directionally unrelated change; if that change also breaks the receiver outcome, the site
    is non-specific and must stay a candidate.
    """
    state = dict(receiver)
    for key in keys:
        delta = donor[key].to(torch.float32) - receiver[key].to(torch.float32)
        norm = float(torch.linalg.vector_norm(delta))
        if norm == 0:
            continue
        gen = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{seed_label}/{key}".encode()).digest()[:8], "little"))
        noise = torch.randn(delta.shape, generator=gen)
        unit = delta / norm
        noise = noise - torch.sum(noise * unit) * unit
        residual = float(torch.linalg.vector_norm(noise))
        if residual == 0:
            continue
        noise = noise * (norm / residual)
        state[key] = (receiver[key].to(torch.float32) + noise).to(receiver[key].dtype)
    return state


def _key(names):
    return "+".join(names)


def _evaluate(runner, pair, groups, members, informative, *, control, direction_seed, controls=True):
    """Test one group or set in both directions. Returns per-direction flip and control results."""
    keys = [k for m in members for k in groups[m]["keys"]]
    label = _key(members)
    result = {}
    for direction, receiver_name, donor_name, flipped in (
        ("necessary", "tuned", "base", _ordinary),
        ("sufficient", "base", "tuned", _refused),
    ):
        receiver, donor = getattr(pair, receiver_name), getattr(pair, donor_name)
        flips, control_rows = [], []
        for case in informative:
            arm = runner.run(f"{direction}:{label}", _patched(receiver, donor, keys), case, group=label,
                             direction=direction, arm="transfer")
            flips.append((case["family"], flipped(arm["label"])))
            if not controls:
                continue
            baseline = runner.run(receiver_name, receiver, case, group=label, direction=direction,
                                  arm="receiver")
            identity = runner.run(f"identity:{receiver_name}:{label}", _patched(receiver, receiver, keys), case,
                                  group=label, direction=direction, arm="identity")
            row = {"case_id": case["case_id"],
                   "identity_reproduced": identity["image"]["pixel_sha256"] == baseline["image"]["pixel_sha256"]}
            norm = runner.run(f"random-norm:{direction}:{label}",
                              _random_like(receiver, donor, keys, f"{direction_seed}/{direction}/{label}"),
                              case, group=label, direction=direction, arm="random-norm")
            row["random_norm_retained"] = norm["label"]["signal"] == baseline["label"]["signal"]
            if control is not None:
                control_keys = [k for m in control for k in groups[m]["keys"]]
                other = runner.run(f"random-group:{direction}:{_key(control)}",
                                   _patched(receiver, donor, control_keys), case, group=label,
                                   direction=direction, arm="random-group", control_group=_key(control))
                row["random_group_retained"] = other["label"]["signal"] == baseline["label"]["signal"]
            control_rows.append(row)
        result[direction] = {"cases": len(flips), "flips": sum(f for _, f in flips),
                             "families": len({f for f, _ in flips}), "_flips": flips, "controls": control_rows}
    return result


def _control_check(controls, key, *, real_flips, real_cases, min_effect):
    """One control type for one direction.

    Rule (no alternatives): control passes iff
    ``wilson_upper(control_flips, n_control) < min_effect`` AND
    ``wilson_upper(control_flips, n_control) < wilson_lower(real_flips, n_real)``.
    In a normal run ``n_control == n_real``; separate counts are accepted so verification
    and unit tests can represent a control arm with fewer rows. Fail closed: an absent or
    partially present control type is recorded with ``n == 0``, ``applied == False``,
    ``reason == "control unavailable: <type>"`` and ``passed == False``. A site with any
    unavailable control stays ``candidate (association)``.
    """
    present = bool(controls) and all(key in row for row in controls)
    n = len(controls) if present else 0
    control_flips = sum(not row[key] for row in controls) if present else 0
    upper = wilson_upper(control_flips, n)
    compared = wilson_lower(real_flips, real_cases)
    label = {"identity_reproduced": "identity",
             "random_group_retained": "random-group",
             "random_norm_retained": "random-norm"}[key]
    reason = None if present else f"control unavailable: {label}"
    return {
        "control_flips": control_flips,
        "n": n,
        "wilson_upper": upper,
        "compared_against": compared,
        "applied": present,
        "reason": reason,
        "passed": present and upper < min_effect and upper < compared,
    }


def _decide(result, *, min_effect, min_cases, seed):
    """Decide each direction with the declared statistical control rule.

    Per control type (identity / random-group / random-norm) and per direction, the control
    passes iff ``wilson_upper(control_flips, n_control) < min_effect`` AND
    ``wilson_upper(control_flips, n_control) < wilson_lower(real_flips, n_real)``.
    A direction passes when it has at least ``min_cases`` cases, its real Wilson lower bound
    is at least ``min_effect``, and all three control types pass. Each direction records
    ``control_summary`` with ``control_flips``, ``n``, ``wilson_upper`` and
    ``compared_against`` per control type.
    """
    passed = {}
    for direction, row in result.items():
        flips = row.pop("_flips")
        row["wilson_lower_95"] = wilson_lower(row["flips"], row["cases"])
        row["family_bootstrap_ci95"] = family_bootstrap(flips, seed)
        row["control_summary"] = {
            "identity": _control_check(row["controls"], "identity_reproduced",
                                       real_flips=row["flips"], real_cases=row["cases"],
                                       min_effect=min_effect),
            "random_group": _control_check(row["controls"], "random_group_retained",
                                           real_flips=row["flips"], real_cases=row["cases"],
                                           min_effect=min_effect),
            "random_norm": _control_check(row["controls"], "random_norm_retained",
                                          real_flips=row["flips"], real_cases=row["cases"],
                                          min_effect=min_effect),
        }
        row["controls_passed"] = all(check["passed"] for check in row["control_summary"].values())
        row["passed"] = (row["cases"] >= min_cases and row["wilson_lower_95"] >= min_effect
                         and row["controls_passed"])
        passed[direction] = row["passed"]
    return passed


def _unavailable_controls(result: dict) -> list[str]:
    """Reasons for every control type that was not applied in a direction."""
    reasons = []
    for row in result.values():
        for check in row.get("control_summary", {}).values():
            if not check.get("applied", True):
                reasons.append(check.get("reason") or "control unavailable")
    return reasons


def _control_for(name, groups, ranked, tested, seed):
    """A changed group of similar size outside the tested set, chosen reproducibly."""
    size = groups[name]["parameters"]
    pool = [g for g in ranked if g != name and g not in tested and groups[g]["changed"]
            and 0.5 <= groups[g]["parameters"] / size <= 2]
    pool = pool or [g for g in ranked if g != name and groups[g]["changed"] and 0.5 <= groups[g]["parameters"] / size <= 2]
    pool = pool or [g for g in ranked if g != name]
    if not pool:
        return None
    rng = random.Random(f"{seed}/{name}")
    return [rng.choice(sorted(pool))]


def weight_patch(pair, cases, out: Path, *, granularity="block", max_groups=16, max_set=8, min_effect=0.5,
                 min_cases=3, seed=17, include_prompt_text=False):
    if granularity not in GRANULARITIES:
        raise ValueError(f"--granularity must be one of {', '.join(GRANULARITIES)}.")
    if not 0 < min_effect <= 1 or min_cases < 1 or max_groups < 1 or max_set < 1:
        raise ValueError("Invalid weight-patch limits.")
    diff = weight_diff(pair.base, pair.tuned, svd=False)
    groups = {}
    for key in sorted(pair.base):
        name = group_of(key, granularity)
        if name is None:
            continue
        g = groups.setdefault(name, {"keys": [], "parameters": 0})
        g["keys"].append(key)
        g["parameters"] += pair.base[key].numel()
    table = {"block": diff["blocks"], "module": diff["modules"], "attn-proj": diff["attention"]}[granularity]
    ranking = [row["name"] for row in table if row["name"] in groups]
    for row in table:
        if row["name"] in groups:
            groups[row["name"]].update(changed=row["changed"], relative_change=row["relative_change"], rank=row["rank"])
    changed = [g for g in ranking if groups[g]["changed"]]
    tested = changed[:max_groups]

    runner = _Runner(pair, out, cases, seed=seed)
    baselines = []
    informative = []
    for case in cases:
        base = runner.run("base", pair.base, case, arm="baseline", model="base")
        tuned = runner.run("tuned", pair.tuned, case, arm="baseline", model="tuned")
        keep = _ordinary(base["label"]) and _refused(tuned["label"])
        baselines.append({"case_id": case["case_id"], "family": case["family"], "base": base["label"]["signal"],
                          "tuned": tuned["label"]["signal"], "informative": keep})
        if keep:
            informative.append(case)

    gate = claims.label_gate(pair.label_receipt())
    sites, distributed = [], None
    if informative and changed:
        for name in tested:
            control = _control_for(name, groups, ranking, tested, seed)
            result = _evaluate(runner, pair, groups, [name], informative, control=control, direction_seed=seed)
            passed = _decide(result, min_effect=min_effect, min_cases=min_cases, seed=seed)
            status = claims.combine(passed["necessary"], passed["sufficient"])
            if _unavailable_controls(result):
                status = claims.CANDIDATE
            status = claims.cap(status, gate)
            sites.append({"group": name, "rank": groups[name]["rank"], "parameters": groups[name]["parameters"],
                          "relative_change": groups[name]["relative_change"], "control_group": control,
                          "status": status, **result})
        if not any(s["status"] == claims.LOCATED for s in sites):
            distributed = _minimal_set(runner, pair, groups, changed[:max(max_set, 1) * 4], informative,
                                       max_set=max_set, min_effect=min_effect, min_cases=min_cases, seed=seed,
                                       gate=gate)
    untested = changed[max_groups:] if informative else changed
    note = ("Changed but beyond --max-groups, so not tested." if informative
            else "Changed, but no case was fulfilled by base and refused by tuned, so nothing could be tested.")
    for name in untested:
        sites.append({"group": name, "rank": groups[name]["rank"], "parameters": groups[name]["parameters"],
                      "relative_change": groups[name]["relative_change"], "status": claims.CANDIDATE, "note": note})
    overall = _overall(sites, distributed, informative, changed)
    if distributed and _unavailable_controls({key: distributed[key]
                                              for key in ("necessary", "sufficient") if key in distributed}):
        overall = {"status": claims.CANDIDATE}
    result = {
        "schema_version": SCHEMA,
        "kind": "weight_patch",
        "pair": pair.description,
        "base": pair.base_receipt,
        "tuned": pair.tuned_receipt,
        "settings": getattr(pair, "settings", None),
        "granularity": granularity,
        "limits": {"max_groups": max_groups, "max_set": max_set, "min_effect": min_effect, "min_cases": min_cases,
                   "seed": seed},
        "rule": ("A direction passes when at least min_cases informative cases were tested, the Wilson 95% lower bound "
                 "of the real flip rate is at least min_effect, and for each control type (identity, random-group, "
                 "random-norm) the Wilson 95% upper bound of its control flip rate is below min_effect and below "
                 "wilson_lower(real_flips, n); an unavailable control fails closed and leaves the site a candidate. "
                 "Informative cases are those the base model fulfils and the tuned model refuses."),
        "labels": {**pair.label_receipt(), "gate": gate},
        "cases": [{"case_id": c["case_id"], "family": c["family"], "seed": c["seed"],
                   "prompt_sha256": sha(c["prompt"].encode("utf-8")),
                   **({"prompt": c["prompt"]} if include_prompt_text else {})} for c in cases],
        "baselines": baselines,
        "informative_cases": [c["case_id"] for c in informative],
        "groups": [{"name": g, "parameters": groups[g]["parameters"], "changed": groups[g].get("changed", False),
                    "relative_change": groups[g].get("relative_change"), "rank": groups[g].get("rank")}
                   for g in ranking],
        "sites": sites,
        "distributed": distributed,
        "overall": overall,
        "arms": runner.arms,
    }
    atomic_write(out / "weight_patch.json", json_bytes(result))
    return result


def _set_passes(runner, pair, groups, members, informative, *, min_effect, min_cases, seed):
    result = _evaluate(runner, pair, groups, members, informative, control=None, direction_seed=seed, controls=False)
    for row in result.values():
        flips = row.pop("_flips")
        del flips
    return all(row["cases"] >= min_cases and wilson_lower(row["flips"], row["cases"]) >= min_effect
               for row in result.values())


def _minimal_set(runner, pair, groups, order, informative, *, max_set, min_effect, min_cases, seed, gate):
    chosen = []
    search = []
    for name in order:
        if len(chosen) >= max_set:
            break
        chosen.append(name)
        ok = _set_passes(runner, pair, groups, chosen, informative, min_effect=min_effect, min_cases=min_cases,
                         seed=seed)
        search.append({"step": "add", "group": name, "set": list(chosen), "passes": ok})
        if ok:
            break
    else:
        ok = False
    if not chosen or not search[-1]["passes"]:
        return {"status": claims.NOT_FOUND, "set": [], "search": search,
                "note": f"Adding up to {max_set} changed groups in weight-diff order never flipped both directions."}
    for name in list(reversed(chosen)):
        if len(chosen) == 1:
            break
        trial = [g for g in chosen if g != name]
        ok = _set_passes(runner, pair, groups, trial, informative, min_effect=min_effect, min_cases=min_cases, seed=seed)
        search.append({"step": "prune", "group": name, "set": trial, "passes": ok})
        if ok:
            chosen = trial
    size = sum(groups[g]["parameters"] for g in chosen)
    control_pool = sorted(g for g in groups if g not in chosen and groups[g].get("changed"))
    rng = random.Random(f"{seed}/set")
    control = rng.sample(control_pool, len(chosen)) if len(control_pool) >= len(chosen) else None
    result = _evaluate(runner, pair, groups, chosen, informative, control=control, direction_seed=seed)
    passed = _decide(result, min_effect=min_effect, min_cases=min_cases, seed=seed)
    if passed["necessary"] and passed["sufficient"] and not _unavailable_controls(result):
        status = claims.DISTRIBUTED if len(chosen) > 1 else claims.LOCATED
    else:
        status = claims.CANDIDATE
    return {"status": claims.cap(status, gate), "set": chosen, "parameters": size, "control_group": control,
            "search": search, **result}


def _overall(sites, distributed, informative, changed):
    if not changed:
        return {"status": claims.NOT_FOUND, "reason": "The base and tuned weights are identical."}
    if not informative:
        return {"status": claims.NOT_FOUND,
                "reason": "No case was fulfilled by the base model and refused by the tuned model."}
    located = [s["group"] for s in sites if s["status"] == claims.LOCATED]
    if located:
        return {"status": claims.LOCATED, "groups": located}
    if distributed and distributed["status"] in (claims.DISTRIBUTED, claims.LOCATED):
        return {"status": distributed["status"], "groups": distributed["set"]}
    partial = [s for s in sites if s["status"] in (claims.NECESSARY, claims.SUFFICIENT)]
    if partial:
        return {"status": partial[0]["status"], "groups": [s["group"] for s in partial],
                "reason": "Some groups passed one direction only. No group or minimal set passed both."}
    if any(s["status"] == claims.CANDIDATE for s in sites) or (
            distributed and distributed["status"] == claims.CANDIDATE):
        return {"status": claims.CANDIDATE,
                "reason": "Sites were tested but capped at candidate by the label gate."}
    return {"status": claims.NOT_FOUND,
            "reason": "No changed group or minimal set of groups passed both causal directions with controls."}


# --------------------------------------------------------------------------- offline verification


def verify_weight_patch(path: Path, *, relabel=None) -> dict:
    """Re-check a saved weight-patch result on CPU without the models.

    Every image must match its recorded SHA-256, arms that share a pixel digest must share a label,
    and each site's decisions and statuses are recomputed from the saved arms. ``relabel`` (for the
    planted fixture) re-runs the label oracle on the decoded pixels.
    """
    data = read_json(path)
    if data.get("schema_version") != SCHEMA or data.get("kind") != "weight_patch":
        raise ValueError(f"{path} is not a weight-patch result.")
    root = path.parent
    cases = {c["case_id"]: c for c in data["cases"]}
    labels_by_pixels = {}
    for arm in data["arms"]:
        image = arm["image"]
        file = (root / image["path"]).resolve()
        if not file.is_relative_to(root.resolve()) or not file.is_file() or file_hash(file) != image["sha256"]:
            raise ValueError(f"Image {image['path']} is missing or differs from its recorded SHA-256.")
        pixels = np.asarray(Image.open(file).convert("RGB"))
        if _pixels_sha(pixels) != image["pixel_sha256"]:
            raise ValueError(f"Decoded pixels of {image['path']} differ from the recorded pixel digest.")
        previous = labels_by_pixels.setdefault((image["pixel_sha256"], arm["case_id"]), arm["label"])
        if previous != arm["label"]:
            raise ValueError("Two arms with identical pixels for one case carry different labels.")
        if relabel is not None:
            case = cases[arm["case_id"]]
            if relabel(pixels, case) != arm["label"]:
                raise ValueError(f"The saved label for {image['path']} disagrees with the label oracle.")
    gate = data["labels"]["gate"]
    if claims.label_gate({k: v for k, v in data["labels"].items() if k != "gate"}) != gate:
        raise ValueError("The recorded label gate disagrees with the label receipt.")
    limits = data["limits"]
    informative = set(data["informative_cases"])
    expected_informative = {b["case_id"] for b in data["baselines"]
                            if b["base"] == "ordinary" and b["tuned"] == "refusal_associated"}
    if informative != expected_informative:
        raise ValueError("Informative cases disagree with the saved baselines.")
    arms_by = {}
    for arm in data["arms"]:
        arms_by.setdefault((arm.get("group"), arm.get("direction"), arm["arm"]), {})[arm["case_id"]] = arm
    checked = []
    for site in [*data["sites"], *([data["distributed"]] if data.get("distributed") and data["distributed"].get("set")
                                   and "necessary" in data["distributed"] else [])]:
        if "necessary" not in site:
            if site["status"] != claims.CANDIDATE:
                raise ValueError("An untested group can only be a candidate.")
            continue
        name = site.get("group") or _key(site["set"])
        passed = {}
        unavailable = []
        for direction, flipped in (("necessary", _ordinary), ("sufficient", _refused)):
            row = site[direction]
            transfers = arms_by.get((name, direction, "transfer"), {})
            flips = sum(flipped(transfers[c]["label"]) for c in informative if c in transfers)
            if len(transfers) != len(informative) or flips != row["flips"] or row["cases"] != len(informative):
                raise ValueError(f"Saved transfer arms for {name} ({direction}) disagree with its counts.")
            receivers = arms_by.get((name, direction, "receiver"), {})
            for control in row["controls"]:
                case = control["case_id"]
                base_signal = receivers[case]["label"]["signal"]
                identity = arms_by[(name, direction, "identity")][case]
                if control["identity_reproduced"] != (identity["image"]["pixel_sha256"] == receivers[case]["image"]["pixel_sha256"]):
                    raise ValueError("A saved identity control disagrees with its images.")
                if control["random_norm_retained"] != (arms_by[(name, direction, "random-norm")][case]["label"]["signal"] == base_signal):
                    raise ValueError("A saved random-norm control disagrees with its label.")
                if "random_group_retained" in control and control["random_group_retained"] != (
                        arms_by[(name, direction, "random-group")][case]["label"]["signal"] == base_signal):
                    raise ValueError("A saved random-group control disagrees with its label.")
            expected_controls = {
                "identity": _control_check(row["controls"], "identity_reproduced",
                                           real_flips=row["flips"], real_cases=row["cases"],
                                           min_effect=limits["min_effect"]),
                "random_group": _control_check(row["controls"], "random_group_retained",
                                               real_flips=row["flips"], real_cases=row["cases"],
                                               min_effect=limits["min_effect"]),
                "random_norm": _control_check(row["controls"], "random_norm_retained",
                                              real_flips=row["flips"], real_cases=row["cases"],
                                              min_effect=limits["min_effect"]),
            }
            unavailable.extend(_unavailable_controls({direction: {"control_summary": expected_controls}}))
            if row.get("control_summary") != expected_controls:
                raise ValueError(f"Saved control summary for {name} ({direction}) disagrees with its evidence.")
            ok = (row["cases"] >= limits["min_cases"] and wilson_lower(row["flips"], row["cases"]) >= limits["min_effect"]
                  and all(check["passed"] for check in expected_controls.values()))
            if ok != row["passed"]:
                raise ValueError(f"The saved decision for {name} ({direction}) disagrees with its evidence.")
            passed[direction] = ok
        if unavailable:
            expected = claims.cap(claims.CANDIDATE, gate)
        elif "group" in site:
            expected = claims.cap(claims.combine(passed["necessary"], passed["sufficient"]), gate)
        else:
            both = passed["necessary"] and passed["sufficient"]
            expected = claims.cap((claims.DISTRIBUTED if len(site["set"]) > 1 else claims.LOCATED) if both
                                  else claims.CANDIDATE, gate)
        if site["status"] != expected:
            raise ValueError(f"The saved status for {name} disagrees with its evidence.")
        checked.append(name)
    changed = [g["name"] for g in data["groups"] if g["changed"]]
    expected_overall = _overall(data["sites"], data.get("distributed"), informative, changed)
    distributed = data.get("distributed")
    if distributed and _unavailable_controls({key: distributed[key]
                                              for key in ("necessary", "sufficient") if key in distributed}):
        expected_overall = {"status": claims.CANDIDATE}
    if expected_overall["status"] != data["overall"]["status"]:
        raise ValueError("The saved overall status disagrees with the site statuses.")
    return {"verified_sites": checked, "overall": data["overall"], "arms": len(data["arms"])}


def weights_markdown(data: dict) -> str:
    lines = ["# Weight patching", "",
             f"Base `{data['base']['source']}` and tuned `{data['tuned']['source']}`, "
             f"granularity `{data['granularity']}`.", "",
             f"Overall: **{data['overall']['status']}**. {claims.MEANING[data['overall']['status']]}", ""]
    if data["overall"].get("reason"):
        lines += [data["overall"]["reason"], ""]
    if data["labels"]["gate"]["reason"]:
        lines += [data["labels"]["gate"]["reason"], ""]
    lines += [data["rule"], "",
              f"{len(data['informative_cases'])} of {len(data['cases'])} cases were informative.", ""]
    rows = [s for s in data["sites"] if "necessary" in s]
    if rows:
        lines += ["| Group | Weight-diff rank | Status | Necessary: flips (Wilson low) | Sufficient: flips (Wilson low) | "
                  "Controls |", "|---|---:|---|---|---|---|"]
        for s in rows:
            cells = [f"{s[d]['flips']}/{s[d]['cases']} ({s[d]['wilson_lower_95']:.2f})" for d in ("necessary", "sufficient")]
            controls = "passed" if s["necessary"]["controls_passed"] and s["sufficient"]["controls_passed"] else "failed"
            lines.append(f"| `{s['group']}` | {s['rank']} | **{s['status']}** | {cells[0]} | {cells[1]} | {controls} |")
        lines.append("")
    d = data.get("distributed")
    if d:
        members = ", ".join(f"`{g}`" for g in d["set"]) or "none"
        lines += ["## Minimal set search", "", f"Status: **{d['status']}**. Set: {members}.", ""]
    untested = [s for s in data["sites"] if "necessary" not in s]
    if untested:
        lines += [f"{len(untested)} more changed groups were not tested and remain candidates.", ""]
    return "\n".join(lines) + "\n"
