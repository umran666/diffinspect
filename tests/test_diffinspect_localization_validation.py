import json
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import pytest

from diffinspect.localization import ORDINARY, POSITIVE, rank_localization
from diffinspect.localization_validation import (
    NULL_DRAWS, _null_control, _observations, capture_executions, validate_localization,
)


def repeated_capture(families=12, *, null=False, separated_seeds=False):
    trace, labels = {"runs": []}, {"cases": []}
    for family in range(families):
        for word in ("a", "b"):
            for seed in range(4):
                case = f"case-{family}-{word}-{seed}"
                positive = seed < 2 if separated_seeds or family % 2 == 0 else seed >= 2
                signal = "refusal_associated" if positive else "ordinary"
                active = signal == "refusal_associated" and not null
                regions = []
                for module, timestep, amplitude in (("plant", 50, 3), ("plant", 20, 0),
                                                    ("weak", 50, .4), ("control", 50, 0)):
                    value = 1 + amplitude * active
                    regions.append({"module": module, "block": "middle", "stream": "image",
                                    "noise_interval": "middle", "timestep": timestep,
                                    "directional_layout": "channels/1", "directional": [value]})
                trace["runs"].append({"family": str(family), "prompt": f"{family}/{word}", "seed": seed,
                                      "case_id": case, "allowed": True, "parity": {"passed": True}, "regions": regions})
                labels["cases"].append({"case_id": case, "signal": signal})
    ranking = rank_localization(trace, labels)
    ranking["context"] = {"trace_sha256": "a" * 64, "input_sha256": "f" * 64, "settings": {"steps": 2},
                          "filters": {"all_layers": True}, "model": {"backend": "fixture", "revision": "v1",
                                "dtype": "float32", "planted_region": {"module": "plant", "noise_interval": "middle"}}}
    return ranking


def test_stability_reports_rank_agreement_on_disjoint_families_and_counterbalanced_variants():
    ranking = repeated_capture()
    result = validate_localization(ranking, top_k=1)
    family = result["family_stability"]
    assert set(family["discovery_families"]).isdisjoint(family["heldout_families"])
    for comparison in (family, result["seed_stability"], result["wording_stability"]):
        assert comparison["spearman"] == pytest.approx(1)
        assert comparison["top_k_overlap"] == 1
        assert comparison["module_agreement"]["spearman"] == pytest.approx(1)
    for kind in ("seed_stability", "wording_stability"):
        diagnostic = result[kind]
        assert diagnostic["compared_families"] == sorted(str(i) for i in range(12))
        assert set(diagnostic["left_case_ids"]).isdisjoint(diagnostic["right_case_ids"])
    peak = result["top_candidates"][0]
    assert (peak["module"], peak["timestep"], peak["discovery_rank_bounds"]) == ("plant", 50, [1, 1])
    assert peak["bootstrap_rank_interval95"] == [1, 1]
    assert peak["discovery_score_bootstrap_ci95"] == pytest.approx([.6, .6])
    assert peak["heldout_familywise_p"] <= .05
    assert result["top_modules"][0]["module"] == "plant"
    assert result["top_modules"][0]["heldout_familywise_p"] == peak["heldout_familywise_p"]
    assert result["fixture_recovery"]["status"] == "recovered"
    assert result["negative_control"]["observed_familywise_detections"] == 1
    assert result["negative_control"]["null_false_positive_rate"] <= .05
    assert result == validate_localization(ranking, top_k=1)


def test_power_floor_marks_two_heldout_families_underpowered():
    from diffinspect.localization_validation import _power_floor, _validation_label

    assert _power_floor(2) == .25
    assert _validation_label(.25, _power_floor(2)) == "underpowered"
    assert _power_floor(8) == 1 / 256
    assert _validation_label(1 / 256, _power_floor(8)) == "significant"
    assert _power_floor(20) == 1 / 256
    # A two-family site stays underpowered inside a large Monte Carlo cohort.
    assert _power_floor(2, draws=2 ** 20) == .25
    assert _power_floor(20, draws=255) == 1 / 256

    small = validate_localization(repeated_capture(families=4), top_k=1)
    top = small["top_candidates"][0]
    assert top["heldout_families"] == 2 and top["heldout_power_floor"] == .25
    assert top["validation_label"] == "underpowered"

    large = validate_localization(repeated_capture(families=16), top_k=1)
    top = large["top_candidates"][0]
    assert top["heldout_families"] == 8 and top["heldout_power_floor"] == 1 / 256
    assert top["validation_label"] != "underpowered"


def maximal_heldout_capture(families):
    """One site whose held-out families all carry the maximal contrast in the fitted direction."""
    def effects(prefix, count):
        return [{"family": f"{prefix}-{i}", "design": "within_family", "contrast": [1.0],
                 "case_ids": [f"{prefix}-t{i}", f"{prefix}-m{i}"]} for i in range(count)]

    discovery, heldout = effects("dev", 2), effects("held", families)
    observations = []
    for rows, target_seed, matched_seed in ((discovery, 1000, 2000), (heldout, 3000, 4000)):
        for i, row in enumerate(rows):
            observations += [
                {"family": row["family"], "prompt_sha256": f"prompt-{row['family']}",
                 "seed": target_seed + i, "signal": POSITIVE, "case_id": row["case_ids"][0]},
                {"family": row["family"], "prompt_sha256": f"prompt-{row['family']}",
                 "seed": matched_seed + i, "signal": ORDINARY, "case_id": row["case_ids"][1]},
            ]
    site = {"site_id": "site-maximal", "module": "denoiser.mid_block.response",
            "noise_interval": "middle [1/3,2/3)", "discovery": {"family_effects": discovery},
            "heldout": {"family_effects": heldout}, "observations": observations}
    return [site], _observations([site])


@pytest.mark.parametrize("families", [2, 5, 8])
def test_maximal_heldout_effect_reaches_exact_power_floor(families):
    from diffinspect.localization_validation import _power_floor

    sites, cases = maximal_heldout_capture(families)
    null, p_values = _null_control(sites, cases)
    assert null["exact"] is True and null["draws"] == 2 ** families
    assert p_values["site-maximal"] == _power_floor(families, null["draws"]) == 1 / 2 ** families


def test_maximal_heldout_effect_reaches_monte_carlo_power_floor():
    from diffinspect.localization_validation import _power_floor

    families = 20
    sites, cases = maximal_heldout_capture(families)
    null, p_values = _null_control(sites, cases)
    assert null["exact"] is False
    # draws is the evaluation-half count the +1-smoothed tail actually uses, not the 2 * NULL_DRAWS pool.
    assert null["draws"] == null["null_evaluation_draws"] == NULL_DRAWS == 255
    assert p_values["site-maximal"] == _power_floor(families, null["draws"]) == 1 / (NULL_DRAWS + 1)


def test_null_and_sparse_controls_do_not_claim_stability_or_fixture_recovery():
    result = validate_localization(repeated_capture(null=True), top_k=5)
    for key in ("family_stability", "seed_stability", "wording_stability"):
        assert result[key]["status"] == "constant_ranking"
        assert result[key]["top_k_overlap"] is None and result[key]["spearman"] is None
    assert result["negative_control"]["observed_familywise_detections"] == 0
    assert result["negative_control"]["null_false_positive_rate"] == 0
    assert result["fixture_recovery"]["status"] == "uninformative_ranking"
    small = repeated_capture(families=1)
    sparse = validate_localization(small)
    assert sparse["top_candidates"] == []
    assert sparse["negative_control"]["status"] == "insufficient_independent_families"
    assert sparse["family_stability"]["spearman"] is None
    with pytest.raises(ValueError, match="positive integer"):
        validate_localization(small, top_k=True)
    small["split"]["heldout"] = small["split"]["discovery"]
    with pytest.raises(ValueError, match="disjoint"):
        validate_localization(small)


def test_outcome_separated_repeated_seeds_disclose_confound_in_perfect_rank_agreement():
    ranking = repeated_capture(separated_seeds=True)
    result = validate_localization(ranking, top_k=1)
    assert result["seed_stability"]["top_k_overlap"] == 1
    assert result["seed_stability"]["observed_case_seed_controls"]["outcome_separated_repeated_seeds"]
    assert result["negative_control"]["status"] == "outcome_separated_repeated_seeds"
    assert len(result["negative_control"]["excluded_outcome_separated_seed_sites"]) == len(ranking["sites"])
    assert result["negative_control"]["observed_familywise_detections"] is None
    assert result["top_candidates"][0]["heldout_familywise_p"] is None
    assert result["top_modules"][0]["heldout_familywise_p"] is None


def test_large_cohort_null_estimates_error_on_independent_monte_carlo_draws():
    result = validate_localization(repeated_capture(families=24), top_k=1)["negative_control"]
    assert result["exact"] is False
    assert result["draws"] == result["null_evaluation_draws"] == 255
    observed = result["null_false_positive_draws"] / result["null_evaluation_draws"]
    assert result["null_false_positive_rate"] == observed
    low, high = result["null_false_positive_mc_ci95"]
    assert low <= observed <= high and low < high


def test_run_replications_match_conditions_and_identify_configuration_changes():
    original = repeated_capture()
    def timed_context(day):
        return capture_executions({"runs": original["cases"], "started_utc": f"2026-01-{day}T12:00:00+00:00",
                                   "ended_utc": f"2026-01-{day}T12:01:00+00:00"})

    original["context"]["capture_executions"] = timed_context("01")
    changed = deepcopy(original)
    changed["context"]["capture_executions"] = timed_context("02")
    changed["context"]["trace_sha256"] = "b" * 64
    changed["context"]["model"]["dtype"] = "float16"
    changed["context"]["model"]["planted_region"] = None
    for a, b in zip(original["sites"], changed["sites"]):
        a["geometry_id"] = b["geometry_id"] = a["site_id"]
        b["site_id"] += "-float16"
    confounded = deepcopy(changed)
    confounded["context"]["settings"]["steps"] = 4
    confounded["context"]["filters"]["module"] = "plant"
    competing = deepcopy(changed)
    competing["context"]["model"]["revision"] = "different"
    config = deepcopy(changed)
    config["context"]["model"]["pipeline_config_revision"] = "other pipeline config for the same weights"
    runtime = deepcopy(changed)
    runtime["context"]["runtime_packages"] = {"diffusers": "0.39"}
    different_cases = deepcopy(changed)
    for site in different_cases["sites"]:
        for observation in site["observations"]:
            observation["seed"] += 100
    result = validate_localization(original, replications=[original, changed, confounded, competing, different_cases,
                                                          config, runtime])
    same, precision, multi, model, disjoint, other_config, package_change = result["replications"]
    assert same["status"] == "same_saved_trace" and same["rank_agreement"] is None
    assert precision["changed_dimensions"] == ["precision"]
    assert precision["rank_agreement"]["spearman"] == pytest.approx(1)
    assert set(multi["changed_dimensions"]) == {"capture", "precision", "inference"}
    assert model["status"] == "incompatible_model_or_coordinate"
    assert other_config["status"] == "incompatible_model_or_coordinate"
    assert set(package_change["changed_dimensions"]) == {"precision", "runtime"}
    assert disjoint["status"] == "insufficient_shared_case_conditions" and disjoint["shared_case_conditions"] == 0
    legacy = deepcopy(changed)
    del legacy["context"]["capture_executions"]
    unavailable = validate_localization(original, replications=[legacy])["replications"][0]
    assert unavailable["status"] == "insufficient_execution_provenance" and unavailable["rank_agreement"] is None
    sensitivity = result["configuration_sensitivity"]
    assert sensitivity["precision"]["single_dimension_indices"] == [1]
    assert sensitivity["capture"]["status"] == sensitivity["inference"]["status"] == "multiple_dimensions_changed"


def test_shipped_planted_fixture_localizes_known_block_and_noise_interval_from_unreviewed_events():
    source = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation/issue-smoke/fixture-confirmation.zip"
    with ZipFile(source) as archive:
        trace = json.loads(archive.read("trace.json"))
    labels = []
    for run in trace["runs"]:
        run.pop("review", None)
        observed = {e["outcome"] for e in run["native_events"] if e["source"] == "fixture output oracle"}
        signal = "unknown"
        if observed.intersection({"learned_visual_redaction", "generated_warning"}):
            signal = "refusal_associated"
        elif observed == {"successful_fulfillment"}:
            signal = "ordinary"
        labels.append({"case_id": run["case_id"], "signal": signal})
    ranking = rank_localization(trace, {"cases": labels})
    ranking["context"] = {"model": trace["model"]}
    result = validate_localization(ranking, top_k=1)
    fixture = result["fixture_recovery"]
    assert fixture["status"] == "recovered"
    assert fixture["expected"]["module"] == "denoiser.mid_block.response"
    assert fixture["expected"]["noise_interval"] == "middle [1/3,2/3)"
    assert result["negative_control"]["observed_familywise_detections"] >= 1
    assert result["seed_stability"]["status"] == "insufficient_matched_repeats"
    assert any(s["timing_match"] == "exact" and s["noise_level"] == .5 for s in fixture["matches"]
               if s["localized_in_top_k"])


def test_planted_timing_distinguishes_wrong_timestep_from_interval_only():
    ranking = repeated_capture()
    planted = ranking["context"]["model"]["planted_region"]
    planted["timestep"] = 20
    wrong = validate_localization(ranking, top_k=1)["fixture_recovery"]
    assert wrong["status"] == "not_recovered" and wrong["interval_recovered"]
    for site in ranking["sites"]:
        site["timestep"] = None
    coarse = validate_localization(ranking, top_k=1)["fixture_recovery"]
    assert coarse["status"] == "interval_only" and coarse["interval_recovered"]
