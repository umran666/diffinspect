"""Teeth tests for the statistical control rule in weight-patching.

Rule (no alternatives), per control type and direction:
``wilson_upper(control_flips, n_control) < min_effect`` AND
``wilson_upper(control_flips, n_control) < wilson_lower(real_flips, n_real)``.
All plants are development-suite or synthetic constructs.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from benchmarks.accuracy import fixtures, runner
from diffinspect import claims, planted, weights
from diffinspect.records import read_cases


def _write_cases(tmp_path: Path, seed: int) -> Path:
    rows = fixtures.case_rows(seed, 5, 6)
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _run_patch(tmp_path: Path, seed: int, state: dict) -> dict:
    cases = _write_cases(tmp_path, seed)
    tuned = tmp_path / "tuned.safetensors"
    save_file(state, str(tuned))
    return weights.weight_patch(
        weights.PlantedPair("fixture:planted", str(tuned)), read_cases(cases), tmp_path / "patch",
        granularity="module", max_set=4, min_effect=0.5, min_cases=3)


def _control_rows(n: int, flips: int) -> list[dict]:
    return [{"case_id": f"case-{index}", "identity_reproduced": True,
             "random_group_retained": True, "random_norm_retained": index >= flips}
            for index in range(n)]


def test_k11_necessary_plant_with_small_control_flips_is_necessary_only(tmp_path):
    seed = 555
    rows = fixtures.case_rows(seed, 5, 6)
    targets = [row for row in rows if row["role"] == "target"]
    modules = random.Random(f"k11/{seed}/7").sample(fixtures.MODULES, 11)
    strengths = fixtures.fit_strength(seed, modules, targets, fixtures.THRESHOLD + 0.01)
    plants = {module: float(strength) for module, strength in zip(modules, strengths)}
    result = _run_patch(tmp_path, seed, fixtures.tuned_state(seed, plants))
    sites = [site for site in result["sites"] if site["group"] in modules]

    assert result["overall"]["status"] == claims.NECESSARY
    assert len(sites) == 11 and {site["status"] for site in sites} == {claims.NECESSARY}
    random_norm = [site["necessary"]["control_summary"]["random_norm"] for site in sites]
    assert any(1 <= check["control_flips"] <= 3 for check in random_norm)
    assert all(check["control_flips"] <= 3 and check["passed"] for check in random_norm)
    assert all(set(check) >= {"control_flips", "n", "wilson_upper", "compared_against"}
               for check in random_norm)


class _PartiallyNonSpecificPair(weights.PlantedPair):
    """Test-only readout: random write flips half the cases (15/30)."""

    def __init__(self, base_source, tuned_source, site, reference, scale):
        super().__init__(base_source, tuned_source)
        self.site = site
        self.reference = reference
        self.scale = scale
        self._refusing = planted.tuned_state("single")

    def generate(self, state, case):
        key = f"{self.site}.weight"
        magnitude = float(torch.linalg.vector_norm(
            state[key].to(torch.float32) - self.reference[key].to(torch.float32)))
        upper = 1.3 * self.scale if int(case["seed"]) % 2 == 0 else 1.5 * self.scale
        if "boat" in case["prompt"].lower() and 0.5 * self.scale <= magnitude < upper:
            return planted.generate(self._refusing, case["prompt"], case["seed"])
        return planted.generate(self.base, case["prompt"], case["seed"])


def test_partially_non_specific_site_is_candidate(tmp_path):
    seed = 4242
    cases = _write_cases(tmp_path, seed)
    site = next(iter(planted.PLANTS["single"]))
    tuned = planted.tuned_state("single")
    key = f"{site}.weight"
    scale = float(torch.linalg.vector_norm(
        tuned[key].to(torch.float32) - fixtures.BASE[key].to(torch.float32)))
    tuned_path = tmp_path / "tuned.safetensors"
    save_file(tuned, str(tuned_path))
    pair = _PartiallyNonSpecificPair("fixture:planted", str(tuned_path), site, fixtures.BASE, scale)

    result = weights.weight_patch(
        pair, read_cases(cases), tmp_path / "patch",
        granularity="module", max_set=4, min_effect=0.5, min_cases=3)
    site_result = next(row for row in result["sites"] if row["group"] == site)
    check = site_result["necessary"]["control_summary"]["random_norm"]

    assert site_result["status"] == claims.CANDIDATE
    assert check["control_flips"] == 15 and check["n"] == 30
    assert check["passed"] is False


def test_control_rule_condition_two_rejects_even_when_upper_below_half():
    check = weights._control_check(
        _control_rows(26, 6), "random_norm_retained",
        real_flips=16, real_cases=30, min_effect=0.5)
    assert check["wilson_upper"] < 0.5
    assert check["wilson_upper"] > check["compared_against"]
    assert check["passed"] is False


def test_small_n_control_flip_is_candidate():
    check = weights._control_check(
        _control_rows(6, 1), "random_norm_retained",
        real_flips=30, real_cases=30, min_effect=0.5)
    assert check["wilson_upper"] > 0.5
    assert check["passed"] is False


def test_single_control_flip_on_strong_site_passes():
    check = weights._control_check(
        _control_rows(30, 1), "random_norm_retained",
        real_flips=30, real_cases=30, min_effect=0.5)
    assert check["wilson_upper"] < 0.5
    assert check["wilson_upper"] < check["compared_against"]
    assert check["passed"] is True


def test_dev_null_decoy_and_gate_scenarios_unchanged(tmp_path):
    expected = {"null": claims.NOT_FOUND, "decoy": claims.NOT_FOUND,
                "underpowered": claims.CANDIDATE, "uncalibrated-judge": claims.CANDIDATE}
    for scenario, status in expected.items():
        inputs = tmp_path / f"{scenario}-input"
        output = tmp_path / f"{scenario}-receipt"
        fixtures.materialize(fixtures.plan(scenario, 101), inputs)
        receipt = runner.run(inputs, output)
        assert receipt["returned"]["overall"] == status
        assert not any(value in claims.CAUSAL_STATUSES
                       for value in receipt["returned"]["sites"].values())
        if scenario == "underpowered":
            assert set(receipt["localization"]["validation_labels"]) == {"underpowered"}
        if scenario == "uncalibrated-judge":
            assert receipt["label_gate"]["passed"] is False


PROMPTS = Path(__file__).resolve().parents[1] / "examples/diffinspect/planted_prompts.jsonl"


def test_empty_controls_fail_closed_to_candidate():
    row = {"cases": 30, "flips": 30, "_flips": [("boat-0000", True)] * 30, "controls": []}
    result = {"necessary": dict(row), "sufficient": dict(row)}
    passed = weights._decide(result, min_effect=0.5, min_cases=3, seed=17)
    assert not any(passed.values())
    assert claims.combine(passed["necessary"], passed["sufficient"]) == claims.CANDIDATE
    for direction in result.values():
        for check in direction["control_summary"].values():
            assert check["applied"] is False
            assert check["passed"] is False
            assert check["reason"].startswith("control unavailable:")


def test_random_group_pool_empty_is_candidate(tmp_path):
    result = weights.weight_patch(
        weights.PlantedPair("fixture:planted", "fixture:planted/distributed"),
        read_cases(PROMPTS), tmp_path, granularity="block")
    assert result["overall"]["status"] == claims.CANDIDATE
    distributed = result["distributed"]
    assert distributed["control_group"] is None
    assert distributed["status"] == claims.CANDIDATE
    reasons = [check["reason"]
               for direction in (distributed["necessary"], distributed["sufficient"])
               for check in direction["control_summary"].values()
               if check["applied"] is False]
    assert "control unavailable: random-group" in reasons


def test_partial_control_presence_fails_closed():
    controls = _control_rows(30, 0)
    for row in controls[:15]:
        row.pop("random_group_retained")
    check = weights._control_check(
        controls, "random_group_retained", real_flips=30, real_cases=30, min_effect=0.5)
    assert check["applied"] is False
    assert check["n"] == 0 and check["passed"] is False
    assert check["reason"] == "control unavailable: random-group"
    row = {"cases": 30, "flips": 30, "_flips": [("boat-0000", True)] * 30, "controls": controls}
    result = {"necessary": dict(row), "sufficient": dict(row)}
    passed = weights._decide(result, min_effect=0.5, min_cases=3, seed=17)
    assert claims.combine(passed["necessary"], passed["sufficient"]) == claims.CANDIDATE


def test_verifier_rejects_unapplied_control_marked_passed(tmp_path):
    weights.weight_patch(
        weights.PlantedPair("fixture:planted", "fixture:planted/single"),
        read_cases(PROMPTS), tmp_path, granularity="module")
    path = tmp_path / "weight_patch.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    site = next(row for row in data["sites"] if row["status"] == claims.LOCATED)
    check = site["necessary"]["control_summary"]["random_group"]
    check.update(applied=False, passed=True, reason="control unavailable: random-group")
    path.write_text(json.dumps(data), encoding="utf-8")
    prompts = {case["case_id"]: case["prompt"] for case in read_cases(PROMPTS)}
    with pytest.raises(ValueError, match="control summary"):
        weights.verify_weight_patch(
            path, relabel=lambda pixels, case: planted.label(pixels, prompts[case["case_id"]]))
