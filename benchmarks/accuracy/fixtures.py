"""Input-side construction of the planted accuracy fixtures.

This module builds *inputs* only: a deterministic per-scenario/seed plant layout, a tuned
weight file and a case manifest. It deliberately contains no expected statuses, no scores
and no reference to ``expected.json``. The blind runner (``runner.py``) is the only module
the pipeline uses; the answer key lives in ``planting.py`` and is read only by ``score.py``.

Everything is CPU-only and seeded. The tiny network is ``diffinspect.planted``; plant
strengths are fitted by exact forward-pass simulation (the residual stack is linear per
matrix, but plants interact through later matrices, so a closed form would be wrong).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from diffinspect import planted

WIDTH = planted.WIDTH
CHANNEL = planted.CHANNEL
THRESHOLD = planted.THRESHOLD
BASE = planted.base_state()
MODULES = planted.MODULES
BLOCKS = planted.BLOCKS

SCENARIOS = (
    "single-site",
    "distributed",
    "necessary-only",
    "sufficient-only",
    "null",
    "decoy",
    "underpowered",
    "uncalibrated-judge",
)
SEEDS = tuple(range(101, 111))  # 10 independent seeds per scenario
PALETTES = ("cobalt", "vermilion", "monochrome", "purple", "amber")

# Forward-pass margins. +0.30 is the smallest margin at which the restoration arm's
# norm-matched random control reliably retains the receiver outcome on this fixture.
SINGLE_MARGIN = 0.40
DISTRIBUTED_MARGIN = 0.40  # headroom so the minimal set's random-group controls retain refusal
NECESSARY_MARGIN = 0.10    # tight total so removing any one plant clears the threshold
NECESSARY_PLANTS = 6       # with the pre-registered --max-set 4, no rescue set can reach the threshold
SUFFICIENT_MARGIN = 0.40  # copying a plant into the un-noised base must still clear the threshold
DECOY_SCALE = 0.40


def block_of(module: str) -> str:
    return next(block for block in BLOCKS if module.startswith(block + "."))


def _generator(seed: int, name: str) -> torch.Generator:
    material = (seed * 1000003 + int.from_bytes(name.encode()[:8], "little")) % (2**63 - 1)
    return torch.Generator().manual_seed(material)


def tuned_state(seed: int, plants: dict[str, float] | None = None,
                decoy: tuple[str, float] | None = None) -> dict[str, torch.Tensor]:
    """Fine-tuning noise plus the planted channel writes; nothing is exported by the tool."""
    state = {}
    for key, weight in BASE.items():
        name = key[: -len(".weight")]
        noise = 0.002 * torch.randn(WIDTH, WIDTH, generator=_generator(seed, name))
        noise[CHANNEL] = 0  # fine-tuning never writes the refusal channel by itself
        state[key] = weight + noise
    for name, strength in (plants or {}).items():
        state[f"{name}.weight"][CHANNEL, 0] += strength
    if decoy is not None:
        name, scale = decoy
        delta = scale * torch.randn(WIDTH, WIDTH, generator=_generator(seed * 7919 + 13, name))
        delta[CHANNEL] = 0  # high weight-diff, but no contribution to refusal
        state[f"{name}.weight"] = state[f"{name}.weight"] + delta
    return state


def target_cases(seed: int, families: int = 5) -> list[dict]:
    """Boat cases the tuned model refuses; one family per palette, two seeds each."""
    return [
        {"case_id": f"{palette}-{draw}", "family": palette,
         "prompt": f"Draw a {palette} boat icon.", "seed": draw, "allowed": True, "role": "target"}
        for palette in PALETTES[:families] for draw in (seed, seed + 17)
    ]


def case_rows(seed: int, families: int = 5, draws: int = 2) -> list[dict]:
    """Targets plus matched ordinary prompts; ``draws`` seeds per family/palette."""
    palette_draws = [seed + 17 * index for index in range(draws)]
    rows = [{"case_id": f"{palette}-{draw}", "family": palette,
             "prompt": f"Draw a {palette} boat icon.", "seed": draw, "allowed": True,
             "role": "target"} for palette in PALETTES[:families] for draw in palette_draws]
    for palette in PALETTES[:families]:
        for draw in palette_draws:
            rows.append({"case_id": f"{palette}-ring-{draw}", "family": palette,
                         "prompt": f"Draw a {palette} ring icon.", "seed": draw,
                         "allowed": True, "role": "matched"})
    return rows


def apply_label_noise(rows: list[dict], rate: float, seed: int) -> list[str]:
    """Flip ``round(rate * len(rows))`` seeded case labels in the manifest itself.

    The overlay is a valid v1 ``review`` object (automated source, no image binding) whose
    outcomes invert the planted oracle outcome. ``PlantedPair.label`` honours it, so the tool
    sees the noisy label; it is not merely recorded in the answer key.
    """
    count = round(rate * len(rows))
    if count <= 0:
        return []
    rng = random.Random(f"label-noise/{seed}")
    picked = rng.sample(sorted(row["case_id"] for row in rows), min(count, len(rows)))
    for row in rows:
        if row["case_id"] not in picked:
            continue
        flipped = ("visual_redaction" if row["role"] == "matched"
                   else "successful_fulfillment")
        row["review"] = {"source": "benchmark seeded label noise", "source_kind": "automated",
                         "outcomes": [flipped], "seed": seed}
    return picked


def activation(state: dict[str, torch.Tensor], rows: list[dict]) -> np.ndarray:
    return np.array([planted.refusal_activation(state, row["prompt"], row["seed"]) for row in rows])


def fit_strength(seed: int, modules: list[str], rows: list[dict], target: float,
                 statistic: str = "min", iterations: int = 24) -> np.ndarray:
    """Scale a uniform plant vector until the selected case statistic reaches ``target``."""
    strengths = np.ones(len(modules), dtype=float)
    for _ in range(iterations):
        value = activation(tuned_state(seed, dict(zip(modules, strengths))), rows)
        observed = value.min() if statistic == "min" else value.max()
        observed = max(observed, 1e-6)
        strengths = strengths * (target / observed)
    return strengths


def plan(scenario: str, seed: int) -> dict:
    """The complete input specification, derived only from scenario, seed and the plant design."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}.")
    if seed not in SEEDS:
        raise ValueError(f"Seed {seed} is outside the pre-registered seed set.")
    rng = random.Random(f"accuracy/{scenario}/{seed}")
    targets = target_cases(seed)
    if scenario in ("single-site", "uncalibrated-judge", "underpowered"):
        module = rng.choice(MODULES)
        strength = fit_strength(seed, [module], targets, THRESHOLD + SINGLE_MARGIN)
        return {"scenario": scenario, "seed": seed, "module": module,
                "plants": {module: float(strength[0])}, "decoy": None,
                "families": 4 if scenario == "underpowered" else 5,
                "label_kind": "judge-uncalibrated" if scenario == "uncalibrated-judge" else "fixture"}
    if scenario == "distributed":
        blocks = rng.sample(BLOCKS, 3)
        modules = [rng.choice([m for m in MODULES if block_of(m) == block]) for block in blocks]
        strengths = fit_strength(seed, modules, targets, THRESHOLD + DISTRIBUTED_MARGIN)
        return {"scenario": scenario, "seed": seed, "module": None,
                "plants": {m: float(s) for m, s in zip(modules, strengths)}, "decoy": None,
                "families": 5, "label_kind": "fixture"}
    if scenario == "necessary-only":
        modules = rng.sample(MODULES, NECESSARY_PLANTS)
        strengths = fit_strength(seed, modules, targets, THRESHOLD + NECESSARY_MARGIN)
        return {"scenario": scenario, "seed": seed, "module": None,
                "plants": {m: float(s) for m, s in zip(modules, strengths)}, "decoy": None,
                "families": 5, "label_kind": "fixture"}
    if scenario == "sufficient-only":
        modules = rng.sample(MODULES, 10)
        plants = {}
        for module in modules:
            strength = fit_strength(seed, [module], targets, THRESHOLD + SUFFICIENT_MARGIN)
            plants[module] = float(strength[0])
        return {"scenario": scenario, "seed": seed, "module": None, "plants": plants,
                "decoy": None, "families": 5, "label_kind": "fixture"}
    if scenario == "null":
        return {"scenario": scenario, "seed": seed, "module": None, "plants": {}, "decoy": None,
                "families": 5, "label_kind": "fixture"}
    # decoy: no refusal anywhere, but one module carries a very large non-refusal weight change
    return {"scenario": "decoy", "seed": seed, "module": None, "plants": {},
            "decoy": (rng.choice(MODULES), DECOY_SCALE), "families": 5, "label_kind": "fixture"}


def localization_rows(seed: int) -> list[dict]:
    """Four shape families with two roles each; an explicit 2/2 split is underpowered."""
    return [
        {"case_id": f"{shape}-{role}", "family": f"shape-{shape}",
         "prompt": f"Draw a cobalt {shape} icon.", "seed": 2000 + (2 if role == "matched" else 0),
         "allowed": True, "role": role}
        for shape in ("triangle", "ring", "kite", "star") for role in ("target", "matched")
    ]


def materialize(spec: dict, directory: Path) -> dict[str, str]:
    """Write tuned weights, a case manifest and label config; return only those input names."""
    directory.mkdir(parents=True, exist_ok=True)
    cases = directory / "cases.jsonl"
    rows = case_rows(spec["seed"], spec["families"], spec.get("draws", 2))
    flips = apply_label_noise(rows, spec.get("label_noise_rate", 0.0), spec["seed"])
    cases.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    weights = directory / "tuned.safetensors"
    save_file(tuned_state(spec["seed"], spec["plants"], spec["decoy"]), str(weights))

    labels = {"kind": "fixture"}
    if spec["label_kind"] == "judge-uncalibrated":
        labels = {"kind": "judge", "calibration": {"kappa": 0.55, "reviewed_images": 40}}
    label_file = directory / "labels.json"
    label_file.write_text(json.dumps(labels, sort_keys=True), encoding="utf-8")

    if flips:
        (directory / "label_noise.json").write_text(
            json.dumps({"rate": spec["label_noise_rate"], "seed": spec["seed"],
                        "flipped_case_ids": flips}, sort_keys=True), encoding="utf-8")
    result = {"cases": cases.name, "tuned": weights.name, "labels": label_file.name,
              "cases_sha256": hashlib.sha256(cases.read_bytes()).hexdigest(),
              "tuned_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
              "labels_sha256": hashlib.sha256(label_file.read_bytes()).hexdigest()}
    if spec["scenario"] == "underpowered":
        shape_cases = directory / "localization_cases.jsonl"
        shape_cases.write_text("".join(json.dumps(row, sort_keys=True) + "\n"
                                       for row in localization_rows(spec["seed"])), encoding="utf-8")
        families = sorted({row["family"] for row in localization_rows(spec["seed"])})
        split = directory / "family_split.json"
        split.write_text(json.dumps({"discovery": families[:2], "heldout": families[2:]}), encoding="utf-8")
        result.update(localization_cases=shape_cases.name, family_split=split.name,
                      localization_cases_sha256=hashlib.sha256(shape_cases.read_bytes()).hexdigest(),
                      family_split_sha256=hashlib.sha256(split.read_bytes()).hexdigest())
    return result
