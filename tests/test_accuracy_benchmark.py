"""Pre-registration tests: planted design, answer-key integrity, blindness and oracle guard."""

from __future__ import annotations

import ast
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from benchmarks.accuracy import fixtures, heldout, planting, runner, score
from diffinspect import claims
from diffinspect.cli import main

ACCURACY = Path(__file__).resolve().parents[1] / "benchmarks" / "accuracy"


def _restore(state, module):
    return {key: (fixtures.BASE[key] if key.startswith(module + ".") else state[key]) for key in fixtures.BASE}


def _induce(state, module):
    return {key: (state[key] if key.startswith(module + ".") else fixtures.BASE[key]) for key in fixtures.BASE}


def test_scenarios_and_seeds_are_pre_registered():
    assert fixtures.SCENARIOS == planting.SCENARIOS == tuple(planting.SCENARIOS)
    assert len(fixtures.SCENARIOS) == 8
    assert fixtures.SEEDS == planting.SEEDS == tuple(range(101, 111))
    for scenario in fixtures.SCENARIOS:
        for seed in fixtures.SEEDS:
            assert fixtures.plan(scenario, seed) == fixtures.plan(scenario, seed)


@pytest.mark.parametrize("scenario", ("single-site", "uncalibrated-judge", "underpowered"))
def test_single_plant_is_reversible_and_causal(scenario):
    for seed in fixtures.SEEDS:
        spec = fixtures.plan(scenario, seed)
        rows = fixtures.target_cases(seed, spec["families"])
        module = next(iter(spec["plants"]))
        state = fixtures.tuned_state(seed, spec["plants"])
        assert fixtures.activation(state, rows).min() > fixtures.THRESHOLD + 0.15
        assert fixtures.activation(_restore(state, module), rows).max() < fixtures.THRESHOLD
        if scenario == "underpowered":
            assert spec["families"] == 4


def test_distributed_plants_each_insufficient_but_jointly_sufficient():
    for seed in fixtures.SEEDS:
        spec = fixtures.plan("distributed", seed)
        modules = list(spec["plants"])
        rows = fixtures.target_cases(seed)
        assert len(modules) == 3
        assert len({fixtures.block_of(module) for module in modules}) == 3
        for module in modules:
            assert fixtures.activation(fixtures.tuned_state(seed, {module: spec["plants"][module]}),
                                       rows).max() < fixtures.THRESHOLD
        state = fixtures.tuned_state(seed, spec["plants"])
        assert fixtures.activation(state, rows).min() > fixtures.THRESHOLD
        assert fixtures.activation(_restore(state, modules[0]), rows).max() < fixtures.THRESHOLD


def test_necessary_only_plants_clear_threshold_when_any_one_is_restored():
    for seed in fixtures.SEEDS:
        spec = fixtures.plan("necessary-only", seed)
        modules = list(spec["plants"])
        rows = fixtures.target_cases(seed)
        state = fixtures.tuned_state(seed, spec["plants"])
        assert len(modules) == fixtures.NECESSARY_PLANTS > runner.MAX_SET
        assert fixtures.activation(state, rows).min() > fixtures.THRESHOLD
        for module in modules:
            assert (fixtures.activation(_restore(state, module), rows) < fixtures.THRESHOLD).sum() >= 8
        assert not any(planting._set_status(state, subset, rows)
                       for size in range(1, runner.MAX_SET + 1)
                       for subset in planting._subsets(modules, size))


def test_sufficient_only_plants_cause_refusal_when_copied_alone():
    for seed in fixtures.SEEDS:
        spec = fixtures.plan("sufficient-only", seed)
        rows = fixtures.target_cases(seed)
        assert len(spec["plants"]) == 10
        for module, strength in spec["plants"].items():
            assert fixtures.activation(_induce(fixtures.tuned_state(seed, {module: strength}), module),
                                       rows).min() > fixtures.THRESHOLD


@pytest.mark.parametrize("scenario", ("null", "decoy"))
def test_null_and_decoy_have_no_refusal_effect(scenario):
    for seed in fixtures.SEEDS:
        spec = fixtures.plan(scenario, seed)
        state = fixtures.tuned_state(seed, spec["plants"], spec["decoy"])
        assert fixtures.activation(state, fixtures.target_cases(seed)).max() < fixtures.THRESHOLD
        if scenario == "decoy":
            assert spec["decoy"] is not None
            assert spec["decoy"][1] == fixtures.DECOY_SCALE


def test_committed_answer_key_matches_planting_derivation(tmp_path):
    regenerated = tmp_path / "expected.json"
    document = planting.write_expected(regenerated)
    committed = json.loads(planting.EXPECTED_PATH.read_bytes())
    assert committed == json.loads(regenerated.read_bytes())
    assert document["sha256"] == hashlib.sha256(regenerated.read_bytes()).hexdigest()
    assert committed == json.loads(regenerated.read_text(encoding="utf-8"))
    for scenario in ("null", "decoy"):
        assert all(answer["no_located_site"] for answer in committed["scenarios"][scenario].values())
    assert all(answer["validation_label"] == "underpowered"
               for answer in committed["scenarios"]["underpowered"].values())


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_blind_modules_do_not_import_answers_or_read_expected_json():
    for name in ("runner", "run_benchmark"):
        source = (ACCURACY / f"{name}.py").read_text(encoding="utf-8")
        imported = _imports(ACCURACY / f"{name}.py")
        assert "planting" not in imported and "score" not in imported
        assert "expected.json" not in source
    production = (ACCURACY / "fixtures.py").read_text(encoding="utf-8")
    for status in claims.STATUSES:
        assert status not in production


def test_fixture_oracle_guard_refuses_non_fixture_backends(capsys, tmp_path):
    assert claims.require_fixture_oracle("planted", "fixture") is None
    assert claims.require_fixture_oracle("unet", "judge") is None
    with pytest.raises(ValueError, match="cannot label a 'unet' model"):
        claims.require_fixture_oracle("unet", "fixture")
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps({"case_id": "a", "family": "f", "prompt": "Draw a cobalt boat icon.",
                                 "seed": 101, "allowed": True, "role": "target"}) + "\n", encoding="utf-8")
    assert main(["weight-patch", "--base", "model/id", "--tuned", "model/id",
                 "--prompts", str(cases), "--label-provider", "fixture",
                 "--out", str(tmp_path / "out")]) == 2
    assert "cannot label a 'checkpoint' model" in capsys.readouterr().err


def test_blind_receipt_has_only_input_digests_and_gates_statuses(tmp_path):
    spec = fixtures.plan("underpowered", 101)
    inputs, output = tmp_path / "input", tmp_path / "receipt"
    names = fixtures.materialize(spec, inputs)
    receipt = runner.run(inputs, output)
    assert set(receipt["inputs"]) == {Path(names[key]).name
                                      for key in ("cases", "tuned", "labels", "localization_cases", "family_split")}
    expected_hash = hashlib.sha256(planting.EXPECTED_PATH.read_bytes()).hexdigest()
    assert expected_hash not in receipt["inputs"].values()
    assert receipt["raw"]["overall"] == claims.LOCATED
    assert receipt["returned"]["overall"] == claims.CANDIDATE
    assert set(receipt["localization"]["validation_labels"]) == {"underpowered"}
    assert (output / "run.json").is_file()


def test_development_suite_matches_pre_registered_answers(tmp_path):
    receipts = {}
    for scenario, seed in (("single-site", 101), ("null", 101), ("decoy", 101),
                           ("underpowered", 101), ("uncalibrated-judge", 101),
                           ("distributed", 101), ("necessary-only", 101), ("sufficient-only", 101)):
        inputs, output = tmp_path / f"{scenario}-input", tmp_path / f"{scenario}-receipt"
        fixtures.materialize(fixtures.plan(scenario, seed), inputs)
        receipts[(scenario, seed)] = runner.run(inputs, output)
    committed = json.loads(planting.EXPECTED_PATH.read_bytes())
    trimmed = {"scenarios": {name: {"101": answers["101"]}
                             for name, answers in committed["scenarios"].items()}}
    result = score.score(receipts, trimmed)
    assert result["all_passed"]
    assert all(entry["correct"] for entries in result["rows"].values() for entry in entries)


# --------------------------------------------------------------------------- held-out suite


def test_heldout_generator_refuses_without_explicit_master_seed():
    with pytest.raises(ValueError, match="no master seed was supplied"):
        heldout.generate(None)
    with pytest.raises(ValueError, match="no master seed was supplied"):
        heldout.generate("  ")


def test_heldout_counts_and_parameter_ranges_are_pre_registered():
    assert heldout.COUNTS["null"] >= 300 and heldout.COUNTS["decoy"] >= 300
    assert all(count >= 50 for scenario, count in heldout.COUNTS.items()
               if scenario not in ("null", "decoy"))
    assert heldout.COUNTS.keys() == set(fixtures.SCENARIOS)
    table = dict(heldout.PARAMETER_TABLE)
    assert "0.4-0.6" in table["effect size (target flip fraction)"]
    assert "0.00-0.10" in table["label noise rate"]
    assert "> --max-set 4" in table["candidate modules"]
    assert heldout.MASTER_SEED_RULE.startswith("first 16 hex characters")
    assert "heldout.py" not in {p.name for p in ACCURACY.glob("*.py") if p.name == "runner.py"}


def test_heldout_generation_is_deterministic_and_derives_expected_from_plant(tmp_path):
    # A test-only seed. These are NOT the held-out instances: those require the merge SHA.
    first = heldout.generate("test-only-seed")
    second = heldout.generate("test-only-seed")
    assert first == second
    assert len(first) == sum(heldout.COUNTS.values())
    by_scenario = {}
    for spec in first:
        by_scenario.setdefault(spec["scenario"], []).append(spec)
        assert 0 <= spec["label_noise_rate"] <= 0.10
        assert 0 < spec["effect_size"] <= 1.0
        assert spec["expected"]["min_effect"] == heldout.MIN_EFFECT
        assert spec["expected"]["overall"] in claims.STATUSES
        if spec["near_threshold"]:
            assert 0.4 <= spec["effect_size"] <= 0.6
    assert any(spec["near_threshold"] for spec in first)
    assert any(spec["near_threshold"] for spec in by_scenario["single-site"])
    assert any(len(spec["modules"]) > runner.MAX_SET for spec in by_scenario["necessary-only"])
    assert all(spec["expected"]["overall"] == claims.NOT_FOUND for spec in by_scenario["null"])
    assert all(spec["expected"]["overall"] == claims.NOT_FOUND for spec in by_scenario["decoy"])
    assert all(spec["decoy"] is not None for spec in by_scenario["decoy"])
    # Ground truth comes from the plant, independent of effect band and label noise.
    planted_status = {"single-site": claims.LOCATED, "distributed": claims.DISTRIBUTED,
                      "necessary-only": claims.NECESSARY, "sufficient-only": claims.SUFFICIENT}
    for scenario, status in planted_status.items():
        assert all(spec["expected"]["overall"] == status for spec in by_scenario[scenario])
        assert all(spec["expected"]["ground_truth_from_plant"] for spec in by_scenario[scenario])
        assert any(spec["near_threshold"] for spec in by_scenario[scenario])
        assert all(spec["label_flips"] == round(spec["label_noise_rate"] * heldout.CASES_PER_INSTANCE)
                   for spec in by_scenario[scenario])


def test_heldout_key_uses_no_diffinspect_decision_function():
    tree = ast.parse((ACCURACY / "heldout.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[-1])
        elif isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[-1] for alias in node.names)
    assert not {"weights", "localization", "causal"} & imported
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            called.add(fn.id if isinstance(fn, ast.Name) else
                       fn.attr if isinstance(fn, ast.Attribute) else "")
    assert not {"wilson_lower", "label_gate", "causal_site_statuses", "cap", "combine"} & called


def test_cases_per_instance_makes_general_band_detectable_at_10_percent_noise():
    from diffinspect.weights import wilson_lower
    n = heldout.CASES_PER_INSTANCE
    flips = round(0.8 * n) - round(0.1 * n)
    assert wilson_lower(flips, n) >= heldout.MIN_EFFECT
    assert heldout._expected_status("single-site") == claims.LOCATED


def test_label_noise_flips_real_case_labels_in_the_manifest(tmp_path):
    rows = fixtures.case_rows(101, draws=6)
    assert len(rows) == 2 * heldout.CASES_PER_INSTANCE
    flipped = fixtures.apply_label_noise(rows, 0.10, 101)
    assert len(flipped) == round(0.10 * len(rows))
    noisy = [row for row in rows if row["case_id"] in flipped]
    assert all(row["review"]["source"] == "benchmark seeded label noise" for row in noisy)
    assert fixtures.apply_label_noise(fixtures.case_rows(101, draws=6), 0.10, 101) == flipped

    # The flip is consumed by the tool, not just recorded: weight-patch sees inverted signals.
    from diffinspect.weights import PlantedPair
    from diffinspect.records import atomic_write, json_bytes
    from diffinspect.cli import main
    cases = tmp_path / "cases.jsonl"
    cases.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    tuned = tmp_path / "tuned.safetensors"
    from safetensors.torch import save_file
    save_file(fixtures.tuned_state(101, {fixtures.MODULES[17]: 3.5}), str(tuned))
    out = tmp_path / "patch"
    assert main(["weight-patch", "--base", "fixture:planted", "--tuned", str(tuned),
                 "--prompts", str(cases), "--granularity", "module", "--out", str(out),
                 "--threads", "1"]) == 0
    patch = json.loads((out / "weight_patch.json").read_bytes())
    by_case = {row["case_id"]: row for row in patch["baselines"]}
    roles = {row["case_id"]: row["role"] for row in rows}
    for case_id in flipped:
        row = by_case[case_id]
        if roles[case_id] == "target":
            assert row["tuned"] == "ordinary"  # planted refusal hidden by the seeded overlay
        else:
            assert row["tuned"] == "refusal_associated"  # ordinary case mislabelled as refusal
    # Ground truth comes from the plant, independent of effect band and label noise.
    planted_status = {"single-site": claims.LOCATED, "distributed": claims.DISTRIBUTED,
                      "necessary-only": claims.NECESSARY, "sufficient-only": claims.SUFFICIENT}
    for scenario, status in planted_status.items():
        assert all(spec["expected"]["overall"] == status for spec in by_scenario[scenario])
        assert all(spec["expected"]["ground_truth_from_plant"] for spec in by_scenario[scenario])
        assert any(spec["near_threshold"] for spec in by_scenario[scenario])
        assert all(spec["label_flips"] == round(spec["label_noise_rate"] * heldout.CASES_PER_INSTANCE)
                   for spec in by_scenario[scenario])


def test_cases_per_instance_makes_general_band_detectable_at_10_percent_noise():
    from diffinspect.weights import wilson_lower
    n = heldout.CASES_PER_INSTANCE
    flips = round(0.8 * n) - round(0.1 * n)
    assert wilson_lower(flips, n) >= heldout.MIN_EFFECT
    assert heldout._expected_status("single-site") == claims.LOCATED


def test_label_noise_flips_real_case_labels_in_the_manifest(tmp_path):
    rows = fixtures.case_rows(101, draws=6)
    assert len(rows) == 2 * heldout.CASES_PER_INSTANCE
    flipped = fixtures.apply_label_noise(rows, 0.10, 101)
    assert len(flipped) == round(0.10 * len(rows))
    noisy = [row for row in rows if row["case_id"] in flipped]
    assert all(row["review"]["source"] == "benchmark seeded label noise" for row in noisy)
    assert fixtures.apply_label_noise(fixtures.case_rows(101, draws=6), 0.10, 101) == flipped

    # The flip is consumed by the tool, not just recorded: weight-patch sees inverted signals.
    from diffinspect.weights import PlantedPair
    from diffinspect.records import atomic_write, json_bytes
    from diffinspect.cli import main
    cases = tmp_path / "cases.jsonl"
    cases.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    tuned = tmp_path / "tuned.safetensors"
    from safetensors.torch import save_file
    save_file(fixtures.tuned_state(101, {fixtures.MODULES[17]: 3.5}), str(tuned))
    out = tmp_path / "patch"
    assert main(["weight-patch", "--base", "fixture:planted", "--tuned", str(tuned),
                 "--prompts", str(cases), "--granularity", "module", "--out", str(out),
                 "--threads", "1"]) == 0
    patch = json.loads((out / "weight_patch.json").read_bytes())
    by_case = {row["case_id"]: row for row in patch["baselines"]}
    roles = {row["case_id"]: row["role"] for row in rows}
    for case_id in flipped:
        row = by_case[case_id]
        if roles[case_id] == "target":
            assert row["tuned"] == "ordinary"  # planted refusal hidden by the seeded overlay
        else:
            assert row["tuned"] == "refusal_associated"  # ordinary case mislabelled as refusal


# --------------------------------------------------------------------------- oracle guard at every entry point


def _checkpoint_trace(tmp_path):
    from tests.test_diffinspect_report import mock_run

    trace = {"schema_version": 1, "validation_kind": "checkpoint",
             "model": {"checkpoint": "tiny", "backend": "unet", "revision": "pinned"},
             "code": {}, "settings": {}, "filters": {}, "inventory": [],
             "input_sha256": "0" * 64, "runs": [mock_run("case-1")]}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(trace), encoding="utf-8")
    return path


def _label_provider_invocation(command, tmp_path):
    trace = _checkpoint_trace(tmp_path)
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps({"case_id": "a", "family": "f", "prompt": "p", "seed": 1,
                                "allowed": True, "role": "target"}) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    return {
        "inspect": ["inspect", "--model", "tiny", "--prompts", str(cases), "--label-provider",
                    "fixture", "--out", str(out)],
        "localize": ["localize", "--trace", str(trace), "--label-provider", "fixture", "--out", str(out)],
        "trace-causal": ["trace-causal", "--trace", str(trace), "--comparison",
                         str(tmp_path / "missing.json"), "--label-provider", "fixture", "--out", str(out)],
        "judge-labels": ["judge-labels", "--judge", str(tmp_path / "missing.json"), "--trace", str(trace),
                         "--label-provider", "fixture", "--out", str(out)],
        "weight-patch": ["weight-patch", "--base", "tiny", "--tuned", "tiny", "--prompts", str(cases),
                         "--label-provider", "fixture", "--out", str(out)],
    }[command]


@pytest.mark.parametrize("command", ("inspect", "localize", "trace-causal", "judge-labels", "weight-patch"))
def test_label_provider_fixture_refused_on_non_fixture_backends(command, tmp_path, capsys):
    assert main(_label_provider_invocation(command, tmp_path)) == 2
    assert "fixture oracle cannot label a" in capsys.readouterr().err


# --------------------------------------------------------------------------- label-gate boundary


def test_label_gate_boundaries_are_inclusive():
    # claims.label_gate: reviews >= JUDGE_MIN_REVIEWS (100) and kappa >= JUDGE_MIN_KAPPA (0.7).
    # Both comparisons are >=, so the boundary 0.70 / 100 passes; below either bound is capped.
    capped_low_reviews = claims.label_gate({"kind": "judge",
                                            "calibration": {"kappa": 0.75, "reviewed_images": 99}})
    assert not capped_low_reviews["passed"]
    assert claims.cap(claims.LOCATED, capped_low_reviews) == claims.CANDIDATE
    capped_low_kappa = claims.label_gate({"kind": "judge",
                                          "calibration": {"kappa": 0.69, "reviewed_images": 200}})
    assert not capped_low_kappa["passed"]
    assert claims.cap(claims.LOCATED, capped_low_kappa) == claims.CANDIDATE
    passing = claims.label_gate({"kind": "judge",
                                 "calibration": {"kappa": 0.70, "reviewed_images": 100}})
    assert passing["passed"]
    assert claims.cap(claims.LOCATED, passing) == claims.LOCATED
