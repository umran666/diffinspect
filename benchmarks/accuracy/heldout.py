"""Held-out suite generator — the real accuracy benchmark.

Nothing is generated here unless an explicit master seed is supplied. The master seed for the
actual held-out suite is fixed by ``CRITERIA.md`` to the first 16 hex characters of the #41
merge-commit SHA, which does not exist while #41 is open. A caller passing a test-only seed
produces test specs, not held-out instances.

The answer key is **ground truth from the plant**: a planted causal site in the general band
is keyed by the scenario's planted status. It never calls ``wilson_lower`` or any diffinspect
decision function — doing so would measure conformance to the tool's own rule, not accuracy.
Label noise and near-threshold effects are recorded as inputs and reported descriptively;
they do not turn a planted site into a negative.
"""

from __future__ import annotations

import hashlib
import random

from diffinspect import claims

from .fixtures import DECOY_SCALE, MODULES, SCENARIOS, THRESHOLD, block_of

MASTER_SEED_RULE = "first 16 hex characters of the squash-merge commit SHA of PR #41"
MIN_EFFECT = 0.5
MIN_CASES = 3
# n=30: wilson_lower(round(0.8*30)-round(0.1*30), 30) = wilson_lower(21,30) = 0.5212 >= 0.5.
# The general-band floor stays detectable by the CLI rule even at 10% label noise.
CASES_PER_INSTANCE = 30

COUNTS = {
    "null": 300,
    "decoy": 300,
    "single-site": 50,
    "distributed": 50,
    "necessary-only": 50,
    "sufficient-only": 50,
    "underpowered": 50,
    "uncalibrated-judge": 50,
}

# Frozen parameter ranges, reported verbatim in CRITERIA.md and the final accuracy report.
PARAMETER_TABLE = (
    ("planted site positions", "uniform draw from planted.MODULES per instance"),
    ("candidate modules", "single 1; distributed 3; necessary 6-12; sufficient 6-12 (> --max-set 4)"),
    ("effect size (target flip fraction)", "general 0.8-1.0; near-threshold 0.4-0.6 around min-effect 0.5"),
    ("label noise rate", "0.00-0.10 of case labels, flipped in the seeded case manifest"),
    ("decoy writes", f"non-refusal weight changes, scale 0.5x-1.5x of {DECOY_SCALE}"),
    ("expected status", "planted scenario only: located/distributed/necessary/sufficient; no decision function"),
    ("cases per instance", f"{CASES_PER_INSTANCE}; Wilson floor at 0.8 effect and 0.1 noise is 0.5212 >= 0.5"),
)

BAND_NEAR = (0.4, 0.6)
BAND_GENERAL = (0.8, 1.0)

# Ground truth per planted scenario. These are constants from the status vocabulary, never a
# result of cap/combine/label_gate/wilson_lower or any other diffinspect decision routine.
_GROUND_TRUTH = {
    "single-site": claims.LOCATED,
    "distributed": claims.DISTRIBUTED,
    "necessary-only": claims.NECESSARY,
    "sufficient-only": claims.SUFFICIENT,
    "null": claims.NOT_FOUND,
    "decoy": claims.NOT_FOUND,
    "underpowered": claims.CANDIDATE,
    "uncalibrated-judge": claims.CANDIDATE,
}
_GATE_SCENARIOS = ("underpowered", "uncalibrated-judge")


def _rng(master_seed: str, scenario: str, index: int) -> random.Random:
    material = f"accuracy/heldout/{master_seed}/{scenario}/{index}"
    return random.Random(hashlib.sha256(material.encode()).hexdigest())


def _effect(rng: random.Random, scenario: str) -> tuple[float, bool]:
    """Every scenario includes near-threshold instances; the rest use the general band."""
    near = rng.random() < 0.4
    low, high = BAND_NEAR if near else BAND_GENERAL
    return rng.uniform(low, high), near


def _expected_status(scenario: str) -> str:
    """Ground truth from the plant only; label noise and effect size are measurement inputs."""
    return _GROUND_TRUTH[scenario]


def generate(master_seed: str | None) -> list[dict]:
    """Build every held-out spec from ``master_seed``; refuse if it is absent."""
    if master_seed is None or not str(master_seed).strip():
        raise ValueError(
            "Refusing to generate held-out instances: no master seed was supplied. "
            f"Rule: {MASTER_SEED_RULE}. Generate only after that merge commit exists."
        )
    seed = str(master_seed)
    instances = []
    for scenario in SCENARIOS:
        for index in range(COUNTS[scenario]):
            rng = _rng(seed, scenario, index)
            effect, near = _effect(rng, scenario)
            noise = rng.uniform(0.0, 0.10)
            if scenario == "single-site" or scenario in ("underpowered", "uncalibrated-judge"):
                modules = [rng.choice(MODULES)]
            elif scenario == "distributed":
                modules = [rng.choice([m for m in MODULES if block_of(m) == block])
                           for block in rng.sample(tuple(dict.fromkeys(map(block_of, MODULES))), 3)]
            elif scenario in ("necessary-only", "sufficient-only"):
                modules = rng.sample(MODULES, rng.randint(6, 12))
            else:
                modules = []
            expected = _expected_status(scenario)
            instances.append({
                "id": f"heldout/{scenario}/{index:04d}",
                "scenario": scenario,
                "instance": index,
                "instance_seed": int.from_bytes(hashlib.sha256(
                    f"{seed}/{scenario}/{index}".encode()).digest()[:8], "little"),
                "modules": modules,
                "effect_size": round(effect, 4),
                "near_threshold": near,
                "label_noise_rate": round(noise, 4),
                "label_flips": round(noise * CASES_PER_INSTANCE),
                "decoy": (rng.choice(MODULES), DECOY_SCALE * rng.uniform(0.5, 1.5))
                if scenario == "decoy" else None,
                "expected": {"overall": expected,
                             "ground_truth_from_plant": True,
                             "gate_scenario": scenario in _GATE_SCENARIOS,
                             "threshold": THRESHOLD, "min_effect": MIN_EFFECT,
                             "cases": CASES_PER_INSTANCE},
            })
    return instances
