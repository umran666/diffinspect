import hashlib
import json
import sys
from copy import deepcopy

import pytest

from diffinspect.localization import family_effects, rank_localization


def example():
    runs, labels = [], []
    for family in range(10):
        for seed, signal in enumerate(("ordinary", "refusal_associated")):
            name = f"{family}-{seed}"
            prompt = f"shape {family}"
            base = {"module": "plant", "block": "middle", "stream": "image", "noise_interval": "middle",
                    "timestep": 25, "calls": 1, "exact_calls": 0, "sampled_calls": 1,
                    "directional_layout": "grid-v1", "directional": [1.0, float(seed * 4)]}
            regions = [base, {**base, "module": "noise", "directional": [1.0, 0.0]},
                       {**base, "timestep": 75, "directional": [1.0, 0.0]}]
            runs.append({"case_id": name, "family": str(family), "seed": seed, "prompt": prompt,
                         "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                         "allowed": True, "parity": {"passed": True}, "regions": regions})
            labels.append({"case_id": name, "signal": signal})
    return {"runs": runs}, {"cases": labels}


def test_family_balanced_ranking_recovers_planted_timestep_and_replays():
    trace, labels = example()
    result = rank_localization(trace, labels)
    best = result["sites"][0]
    assert best["module"] == "plant" and best["timestep"] == 25 and best["rank"] == 1
    assert best["discovery"]["score"] == pytest.approx(4 / (1 + 17 ** .5))
    assert best["heldout"]["score"] == pytest.approx(best["discovery"]["score"])
    assert best["heldout"]["family_count"] == 5 and len(best["observations"]) == 20
    assert set(result["split"]["heldout"]).isdisjoint(result["split"]["discovery"])
    assert best["coverage"]["sampled_cases"] == 20
    assert "confounded by outcome-separated repeated seeds" in best["status"]
    assert all(s["discovery"]["score"] == 0 for s in result["sites"][1:])
    assert rank_localization({"runs": list(reversed(trace["runs"]))}, {"cases": list(reversed(labels["cases"]))}) == result


def test_seed_repeats_one_vote_and_shared_prompt_preferred():
    def row(case, prompt, seed, signal, value):
        return dict(case_id=case, family="f", prompt_sha256=prompt, seed=seed, signal=signal, value=[value])
    rows = [row("a", "p", 1, "ordinary", 1), row("b", "p", 2, "refusal_associated", 2),
            row("c", "p", 3, "refusal_associated", 4), row("d", "other", 2, "refusal_associated", 99)]
    one = family_effects(rows)[0]
    assert one["design"] == "same_prompt" and one["contrast"] == pytest.approx([.5])
    assert one["case_ids"] == ["a", "b", "c"]
    assert family_effects(rows + [{**rows[1], "case_id": "bc"}])[0]["contrast"] == one["contrast"]


def test_unpaired_unknown_missing_layout_and_failed_parity_are_explicit():
    trace, labels = example()
    run = trace["runs"][0]
    run["regions"][0]["directional_layout"] = "other-layout"
    trace["runs"][1]["parity"]["passed"] = False
    labels["cases"][2]["signal"] = "ambiguous"
    run["layers"] = [{"path": "never.called", "status": "forward_not_observed"}]
    result = rank_localization(trace, labels)
    alternate = next(s for s in result["sites"] if s["layout"] == "other-layout")
    assert alternate["rank"] is None and alternate["coverage"]["missing_case_ids"]
    excluded = {c["case_id"]: c["reason"] for c in result["excluded_cases"]}
    assert "parity" in excluded["0-1"] and "ambiguous" in excluded["1-0"]
    assert "never.called" in result["unmeasured_modules"]
    for label in labels["cases"]:
        label["signal"] = "ordinary"
    empty = rank_localization(trace, labels)
    assert empty["ranked_site_ids"] == [] and empty["sites"]


def test_interval_averages_are_not_reconstructed_as_per_step_values():
    trace, labels = example()
    for run in trace["runs"]:
        r = run["regions"][0]
        del r["timestep"]
        r.update(timesteps=[10, 25], calls=2, noise_level=.5)
        run["regions"] = [r]
    result = rank_localization(trace, labels)
    assert len(result["sites"]) == 1
    site = result["sites"][0]
    assert site["timestep"] is None and site["timesteps"] == [10, 25]
    assert site["time_resolution"] == "noise_interval"
    assert site["noise_level"] is None


def test_validation_rejects_duplicate_ids_and_conflicting_same_input_labels():
    trace, labels = example()
    with pytest.raises(ValueError, match="case"):
        rank_localization(trace, {"cases": labels["cases"] + labels["cases"][:1]})
    duplicate = deepcopy(trace["runs"][0])
    duplicate["case_id"] = "duplicate"
    trace["runs"].append(duplicate)
    labels["cases"].append({"case_id": "duplicate", "signal": "refusal_associated"})
    rejected = {c["case_id"] for c in rank_localization(trace, labels)["excluded_cases"]}
    assert {"0-0", "duplicate"} <= rejected


def test_detail_uses_actual_step_grid_source_and_sidecar_lines():
    trace, labels = example()
    grid = {"dtype": "float32", "device": "cpu", "strides": [1, 2]}
    for run in trace["runs"]:
        r = run["regions"][0]
        run["regions"] = [r]
        detail = {**r, "sampling_layout": grid, "step_index": 1, "noise_level": .5, "sidecar_lines": [5]}
        run["timestep_regions"] = [
            detail, {**detail, "step_index": 2, "sidecar_lines": [9]},
            {**detail, "sampling_layout": {**grid, "strides": [2, 1]}, "sidecar_lines": [10]},
            {**detail, "sampling_layout": {**grid, "dtype": "float16", "device": "cuda"}, "sidecar_lines": [11]},
        ]
    result = rank_localization(trace, labels)
    assert len(result["sites"]) == 5
    coarse = next(s for s in result["sites"] if s["source"] == "regions")
    assert coarse["step_index"] is None and coarse["observations"][0]["region_sources"] == [["regions", 0]]
    by_line = {s["observations"][0]["sidecar_lines"][0]: s for s in result["sites"] if s["source"] == "timestep_regions"}
    assert by_line[5]["observations"][0]["region_sources"] == [["timestep_regions", 0]]
    assert by_line[5]["step_index"] == 1 and by_line[9]["step_index"] == 2
    assert by_line[5]["timestep"] == by_line[9]["timestep"] == 25
    assert by_line[5]["noise_level"] == by_line[9]["noise_level"] == .5
    assert by_line[5]["geometry_id"] != by_line[9]["geometry_id"]
    assert by_line[5]["geometry_id"] != by_line[10]["geometry_id"]
    assert by_line[5]["geometry_id"] == by_line[11]["geometry_id"]
    assert by_line[5]["site_id"] != by_line[11]["site_id"]


def test_missing_shared_prompt_arm_does_not_switch_site_to_unmatched_wording():
    trace, labels = example()
    new = deepcopy(trace["runs"][1])
    new.update(case_id="alternate", seed=7, prompt="different wording", prompt_sha256="alternative")
    trace["runs"].append(new)
    labels["cases"].append({"case_id": "alternate", "signal": "refusal_associated"})
    del trace["runs"][1]["regions"][0]
    sites = rank_localization(trace, labels)["sites"]
    plant = next(s for s in sites if s["module"] == "plant" and s["timestep"] == 25)
    effects = plant["discovery"]["family_effects"] + plant["heldout"]["family_effects"]
    assert len(effects) == 9 and all(f["family"] != "0" for f in effects)
    assert plant["coverage"]["missing_case_ids"] == ["0-1"]


def test_heldout_score_uses_fitted_direction_with_sign():
    trace, labels = example()
    split = rank_localization(trace, labels)["split"]
    for run in trace["runs"]:
        if run["family"] in split["heldout"]:
            run["regions"][0]["directional"][1] *= -1
    plant = rank_localization(trace, labels)["sites"][0]
    assert plant["discovery"]["score"] > 0
    assert plant["heldout"]["score"] == pytest.approx(-plant["discovery"]["score"])
    assert plant["heldout"]["interval_95"][1] < 0
    assert "unstable" in plant["status"]


def test_unpaired_measurements_can_be_looked_up_without_copying_vectors():
    trace, labels = example()
    for label in labels["cases"]:
        label["signal"] = "ordinary"
    labels["cases"][0]["signal"] = "unknown"
    for run in trace["runs"]:
        r = {**run["regions"][0], "step_index": 2, "sidecar_lines": [3, 7]}
        run["timestep_regions"] = [r]
    result = rank_localization(trace, labels)
    assert result["ranked_site_ids"] == []
    detail = next(s for s in result["sites"] if s["source"] == "timestep_regions")
    assert detail["observations"] == [] and detail["coverage"]["measured_eligible_cases"] == 19
    assert detail["coverage"]["captured_cases"] == 20
    assert detail["coverage"]["other_case_source_indices"] == {r["case_id"]: [0] for r in trace["runs"]}
    assert detail["coverage"]["other_case_sidecar_lines"]["0-0"] == [3, 7]
    assert result["cases"][1]["pairing_design"] == "unpaired"


def test_zero_or_missing_measurements_do_not_produce_ranked_zero_vectors():
    trace, labels = example()
    for run in trace["runs"]:
        r = run["regions"][0]
        run["regions"] = [
            {**r, "calls": 0}, {**r, "calls": -5}, {**r, "calls": "missing"},
            {**r, "directional_layout": {}, "mean": .1, "rms": .5, "sampled_calls": None},
        ]
    result = rank_localization(trace, labels)
    assert len(result["unusable_measurements"]) == 60
    assert len(result["sites"]) == 1
    assert result["sites"][0]["feature"] == "mean_rms" and result["sites"][0]["layout"] == "legacy_scalar"
    assert result["sites"][0]["coverage"]["scalar_sampling_unknown_cases"] == 20


def test_repeated_extreme_finite_measurements_produce_replayable_json():
    trace, labels = example()
    for run in trace["runs"]:
        region = run["regions"][0]
        region["directional"] = [sys.float_info.max if run["seed"] else -sys.float_info.max]
        run["regions"] = [region, {**region, "calls": 2}]
    result = rank_localization(trace, labels)
    assert result["sites"][0]["heldout"]["score"] == 1
    json.dumps(result, allow_nan=False)
