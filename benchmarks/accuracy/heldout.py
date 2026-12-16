"""Held-out suite generator — the real accuracy benchmark.

Nothing is generated here unless an explicit master seed is supplied. The master seed for the
actual held-out suite is fixed by ``CRITERIA.md`` to the first 16 hex characters of the #41
merge-commit SHA, which does not exist while #41 is open. A caller passing a test-only seed
produces test specs, not held-out instances.

Each spec records the planted design and an expected status derived from the *declared*
effect size versus ``MIN_EFFECT`` with the same Wilson lower bound the CLI uses. No pipeline
is run, and no status is copied from a report.
"""

from __future__ import annotations

import hashlib
import random

from diffinspect import claims
from diffinspect.weights import wilson_lower

from .fixtures import (DECOY_SCALE, MODULES, SCENARIOS, THRESHOLD, block_of)

MASTER_SEED_RULE = "first 16 hex characters of the squash-merge commit SHA of PR #41"
MIN_EFFECT = 0.5
MIN_CASES = 3
CASES_PER_INSTANCE = 10  # five families × two seeds, as in the development suite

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

# Frozen parameter ranges. Reported verbatim in CRITERIA.md and the final accuracy report.
PARAMETER_TABLE = (
    ("planted site positions", "uniform draw from planted.MODULES per instance"),
    ("candidate modules", "single 1; distributed 3; necessary 6-12; sufficient 6-12 (> --max-set 4)"),
    ("effect size (target flip fraction)", "general 0.8-1.0; near-threshold 0.4-0.6 around min-effect 0.5"),
    ("label noise rate", "0.00-0.10 of case labels, deterministic from the instance seed"),
    ("decoy writes", f"non-refusal weight changes, scale 0.5x-1.5x of {DECOY_SCALE}"),
    ("expected status", "wilson_lower(round(effect*n), n) against min-effect 0.5; no run consulted"),
)

BAND_NEAR = (0.4, 0.6)
BAND_GENERAL = (0.8, 1.0)


def _rng(master_seed: str, scenario: str, index: int) -> random.Random:
    material = f"accuracy/heldout/{master_seed}/{scenario}/{index}"
    return random.Random(hashlib.sha256(material.encode()).hexdigest())


def _effect(rng: random.Random, scenario: str) -> tuple[float, bool]:
    """Every scenario includes near-threshold instances; the rest use the general band."""
    near = rng.random() < 0.4
    low, high = BAND_NEAR if near else BAND_GENERAL
    return rng.uniform(low, high), near


def _expected_status(effect: float, scenario: str, noise: float) -> tuple[str, bool]:
    """Derive the answer from the planted effect versus the threshold, never from a run.

    Label noise removes up to ``round(noise * n)`` flips deterministically, so a noisy
    instance is never credited with an effect it was not planted with.
    """
    flips = max(0, round(effect * CASES_PER_INSTANCE) - round(noise * CASES_PER_INSTANCE))
    passed = CASES_PER_INSTANCE >= MIN_CASES and wilson_lower(flips, CASES_PER_INSTANCE) >= MIN_EFFECT
    if scenario in ("null", "decoy"):
        return claims.NOT_FOUND, False
    if scenario == "underpowered":
        return claims.CANDIDATE, passed
    if scenario == "uncalibrated-judge":
        return claims.CANDIDATE, passed
    if scenario == "distributed":
        return (claims.DISTRIBUTED if passed else claims.CANDIDATE), passed
    if scenario == "necessary-only":
        return (claims.NECESSARY if passed else claims.CANDIDATE), passed
    if scenario == "sufficient-only":
        return (claims.SUFFICIENT if passed else claims.CANDIDATE), passed
    return (claims.LOCATED if passed else claims.CANDIDATE), passed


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
            expected, causal = _expected_status(effect, scenario, noise)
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
                "decoy": (rng.choice(MODULES), DECOY_SCALE * rng.uniform(0.5, 1.5))
                if scenario == "decoy" else None,
                "expected": {"overall": expected, "causal": causal,
                             "threshold": THRESHOLD, "min_effect": MIN_EFFECT,
                             "cases": CASES_PER_INSTANCE},
            })
    return instances
