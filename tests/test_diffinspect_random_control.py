"""Teeth tests for the norm-matched random control in weight-patching.

All plants here are development-suite/synthetic constructs. No held-out instance or answer
key is read. The tests pin the null: same ``‖Δ‖``, random direction over the full module,
with the component along the applied change removed.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from benchmarks.accuracy import fixtures
from diffinspect import claims, planted, weights
from diffinspect.records import read_cases


def _run_patch(tmp_path: Path, seed: int, state: dict, *, max_set: int = 4) -> dict:
    rows = fixtures.case_rows(seed, 5, 6)
    cases = tmp_path / "cases.jsonl"
    cases.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    tuned = tmp_path / "tuned.safetensors"
    save_file(state, str(tuned))
    return weights.weight_patch(
        weights.PlantedPair("fixture:planted", str(tuned)), read_cases(cases), tmp_path / "patch",
        granularity="module", max_set=max_set, min_effect=0.5, min_cases=3)


def _sparse_necessary_state(seed: int) -> tuple[dict, list[str]]:
    rows = fixtures.case_rows(seed, 5, 6)
    targets = [row for row in rows if row["role"] == "target"]
    modules = random.Random(f"test-modules/{seed}/7").sample(fixtures.MODULES, 6)
    strengths = fixtures.fit_strength(seed, modules, targets, fixtures.THRESHOLD + 0.10)
    plants = {module: float(strength) for module, strength in zip(modules, strengths)}
    return fixtures.tuned_state(seed, plants), modules


def test_random_control_matches_delta_norm_and_uses_full_module():
    key = f"{fixtures.MODULES[17]}.weight"
    receiver = fixtures.tuned_state(4242, {fixtures.MODULES[17]: 1.0})
    donor = fixtures.BASE
    control = weights._random_like(receiver, donor, [key], "test/orthogonal")
    delta = donor[key].to(torch.float32) - receiver[key].to(torch.float32)
    noise = control[key].to(torch.float32) - receiver[key].to(torch.float32)

    assert float(torch.linalg.vector_norm(noise)) == pytest.approx(
        float(torch.linalg.vector_norm(delta)), rel=1e-5)
    assert float(torch.sum(noise * delta)) == pytest.approx(0.0, abs=1e-4)
    assert bool(torch.count_nonzero(noise[fixtures.CHANNEL, 1:]))  # full module, not just changed channel
    assert bool(torch.count_nonzero(noise[: fixtures.CHANNEL]))  # rows outside the refusal channel


def test_sparse_channel_only_necessary_plant_is_necessary_only(tmp_path):
    seed = 4242
    state, modules = _sparse_necessary_state(seed)
    result = _run_patch(tmp_path, seed, state)
    statuses = {site["group"]: site["status"] for site in result["sites"] if site["group"] in modules}

    assert result["overall"]["status"] == claims.NECESSARY
    assert statuses and set(statuses.values()) == {claims.NECESSARY}


def test_non_specific_site_stays_candidate_when_random_write_breaks_refusal(tmp_path, monkeypatch):
    seed = 4242
    module = fixtures.MODULES[17]
    targets = [row for row in fixtures.case_rows(seed, 5, 6) if row["role"] == "target"]
    strength = float(fixtures.fit_strength(seed, [module], targets, fixtures.THRESHOLD + 0.40)[0])
    state = fixtures.tuned_state(seed, {module: strength})

    # A synthetic non-specific control: the same-magnitude random write behaves exactly like
    # the applied change, so it breaks refusal in both directions.
    def donor_like(receiver, donor, keys, seed_label):
        patched = dict(receiver)
        for key in keys:
            patched[key] = donor[key]
        return patched

    monkeypatch.setattr(weights, "_random_like", donor_like)
    result = _run_patch(tmp_path, seed, state)
    site = next(site for site in result["sites"] if site["group"] == module)
    assert site["status"] == claims.CANDIDATE
    assert not site["necessary"]["controls_passed"] or not site["sufficient"]["controls_passed"]


def test_distributed_set_survives_fix(tmp_path):
    seed = 4242
    targets = [row for row in fixtures.case_rows(seed, 5, 6) if row["role"] == "target"]
    modules = [fixtures.MODULES[index] for index in (2, 12, 22)]
    strengths = fixtures.fit_strength(seed, modules, targets, fixtures.THRESHOLD + 0.15)
    plants = {module: float(strength) for module, strength in zip(modules, strengths)}
    result = _run_patch(tmp_path, seed, fixtures.tuned_state(seed, plants))

    assert result["overall"]["status"] == claims.DISTRIBUTED
    assert result["distributed"]["status"] == claims.DISTRIBUTED
