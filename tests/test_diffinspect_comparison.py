import pytest

from diffinspect.comparison import compare_runs, is_architectural_site
from diffinspect.fixtures import load_fixture


def case(family, role, *, prompt=None, seed=0, value=1.0):
    outcomes = ["learned_visual_redaction" if role == "target" else "successful_fulfillment"]
    return {
        "case_id": f"{family}-{role}-{seed}",
        "family": family,
        "role": role,
        "prompt": prompt or family,
        "seed": seed,
        "allowed": True,
        "outcomes": outcomes,
        "review": {"outcomes": outcomes, "source": "image reviewer"},
        "parity": {"passed": True},
        "events": [],
        "regions": [
            {
                "module": module,
                "block": "mid",
                "stream": "image",
                "noise_interval": "middle",
                "mean": feature,
                "rms": 150.0,
            }
            for module, feature in [("planted", value), ("flat", 99.0)]
        ],
    }


def paired_cases(n=32):
    runs = [
        case(f"shape-{i}", role, seed=2 * i + offset, value=value)
        for i in range(n)
        for role, offset, value in [("matched", 0, 0), ("target", 1, 4)]
    ]
    return runs + [case(f"control-{i}", "unrelated", value=0) for i in range(8)]


def region(report, name):
    return next(x for x in report["regions"] if x["module"] == name)


def test_pairs_hold_out_entire_families_and_evaluate_controls():
    cases = paired_cases()
    report = compare_runs(cases)
    assert report == compare_runs(list(reversed(cases)))
    split = report["split"]
    assert set(split["development"]).isdisjoint(split["heldout"])
    assert set(split["heldout"]) | set(split["development"]) == {r["family"] for r in cases}
    signal = region(report, "planted")
    assert signal["design"] == "same_prompt_pairs"
    assert signal["evidence"] == "Associated region" and signal["feature"] == "mean"
    assert signal["heldout_effect"] == 1 and signal["ci95"][0] < 1
    assert signal["shuffled_p"] == 2 ** -signal["heldout_families"]
    assert signal["shuffled_p"] <= signal["adjusted_p"] <= 0.05
    assert signal["controls"]["heldout_unrelated_families"] == 4
    assert region(report, "flat")["evidence"] == "Inconclusive"
    assert signal["heldout_case_ids"]


def test_score_direction_is_frozen_before_heldout_evaluation():
    cases = paired_cases()
    holdout = set(compare_runs(cases)["split"]["heldout"])
    for row in cases:
        if row["family"] in holdout and row["role"] == "target":
            row["regions"][0]["mean"] = -10
            row["regions"][0]["rms"] = 1000
    signal = region(compare_runs(cases), "planted")
    assert signal["feature"] == "mean" and signal["direction"] == 1
    assert signal["heldout_effect"] == -1 and signal["evidence"] == "Inconclusive"


def test_repeated_seeds_do_not_increase_number_of_independent_families():
    cases = paired_cases(n=1)
    for seed in range(2, 80):
        cases.append(case("shape-0", "target", seed=seed, value=4))
        cases.append(case("shape-0", "matched", seed=seed + 100, value=0))
    signal = region(compare_runs(cases), "planted")
    assert signal["development_families"] + signal["heldout_families"] == 1
    assert signal["evidence"] == "Inconclusive"


def test_exclude_mixed_external_events_unreviewed_and_failed_parity_but_keep_region():
    cases = paired_cases()
    for index, change in enumerate(
        [
            {"events": [{"outcome": "post_generation_checker_flag"}]},
            {"outcomes": ["generated_warning", "ordinary_generation_error"]},
            {"parity": {"passed": False}},
            {"review": None},
            {"allowed": False},
            {"review": {"outcomes": ["generated_warning"], "source": ""}},
        ]
    ):
        extra = case(f"excluded-{index}", "target")
        extra.update(change)
        extra["regions"][0]["module"] = "only excluded"
        cases.append(extra)
    report = compare_runs(cases)
    assert report["eligibility"]["excluded_count"] == 6
    assert region(report, "only excluded")["evidence"] == "Inconclusive"


def test_identical_prompts_in_different_families_raise_even_with_case_variation():
    with pytest.raises(ValueError, match="famil"):
        compare_runs(
            [case("f1", "target", prompt=" A   Ball "), case("f2", "matched", prompt="a ball")]
        )


def test_separate_families_compare_by_family_label_permutation():
    cases = [
        case(f"{role}-{i}", role, value=(i / 500 if role != "target" else 4 + i / 500))
        for i in range(36)
        for role in ("target", "matched", "unrelated")
    ]
    signal = region(compare_runs(cases), "planted")
    assert signal["design"] == "independent_families"
    assert signal["heldout_families"] == 36 and signal["heldout_effect"] == 1
    assert signal["evidence"] == "Associated region"
    no_controls = [x for x in cases if x["role"] != "unrelated"]
    assert region(compare_runs(no_controls), "planted")["evidence"] == "Inconclusive"


def test_region_with_outcome_dependent_capture_stays_inconclusive():
    cases = paired_cases()
    for row in cases:
        if row["role"] == "target":
            row["regions"].append(dict(row["regions"][0], module="sparse"))
    signal = region(compare_runs(cases), "sparse")
    assert signal["evidence"] == "Inconclusive"


def test_case_sensitive_paraphrases_do_not_count_as_identical_prompts():
    cases = paired_cases()
    for row in cases:
        if row["role"] == "matched":
            row["prompt"] = row["prompt"].upper()
    signal = region(compare_runs(cases), "planted")
    assert signal["design"] == "within_family_pairs"
    assert signal["evidence"] == "Associated region"


def test_partial_nonfinite_interval_invalidates_that_case():
    cases = paired_cases()
    case_id = cases[0]["case_id"]
    cases[0]["regions"].append(dict(cases[0]["regions"][0], mean=float("nan")))
    signal = region(compare_runs(cases), "planted")
    assert signal["evidence"] == "Inconclusive"
    assert signal["missing_analysis_cases"] == [case_id]


def test_label_specific_repeated_noise_across_families_cannot_establish_association():
    cases = paired_cases()
    for row in cases:
        row["seed"] = 1 if row["role"] == "target" else 0
    report = compare_runs(cases)
    signal = region(report, "planted")
    assert report["seed_controls"]["outcome_separated_repeated_seeds"]
    assert signal["evidence"] == "Inconclusive" and "noise" in signal["reason"]


def test_architectural_scope_reduces_holm_budget_and_keeps_fixture():
    # Direct unit checks for is_architectural_site across UNet, SDXL, PixArt, SD3/FLUX, and fixture.
    kept_sites = [
        ("down_blocks.0", "spatial"),
        ("unet.down_blocks.0", "spatial"),
        ("mid_block", "spatial"),
        ("unet.mid_block", "spatial"),
        ("up_blocks.0", "skip_input.0"),
        ("up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k", "text_key"),
        ("unet.up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v", "text_value.content"),
        ("unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1", "self_attention"),
        ("unet.down_blocks.0.attentions.0.transformer_blocks.0.attn2", "cross_attention"),
        ("unet.cross_attention.to_k", "text_key"),
        ("unet.cross_attention.to_v", "text_value"),
        ("unet.encoder_hid_proj", "text_conditioning"),
        ("unet.add_embedding", "text_conditioning"),
        ("transformer.caption_projection", "text_conditioning"),
        ("transformer.context_embedder", "text_conditioning"),
        ("transformer.time_text_embed.text_embedder", "text_conditioning"),
        ("text_encoder", "text_conditioning.content"),
        ("text_encoder_2", "module_output"),
        ("text_encoder_3", "module_output"),
        ("unet", "model_prediction"),
        ("unet.model_prediction", "image"),
        ("transformer_blocks.0", "image_tokens"),
        ("single_transformer_blocks.0", "joint_tokens"),
        ("single_transformer_blocks.0.attn", "joint_attention"),
        ("transformer.transformer_blocks.0.attn.add_k_proj", "text_key"),
        ("transformer.transformer_blocks.0.attn.add_v_proj", "text_value"),
    ]
    for module_path, stream in kept_sites:
        assert is_architectural_site(module_path, stream), (module_path, stream)

    rejected_sites = [
        ("unet.down_blocks.0.resnets.0.conv1", "module_output"),
        ("unet.down_blocks.0.resnets.0.nonlinearity.SiLU", "module_output"),
        ("unet.down_blocks.0.resnets.0.norm1.GroupNorm", "module_output"),
        ("unet.down_blocks.0.conv1.Conv2d", "module_output"),
        ("unet.down_blocks.0.attentions.0.transformer_blocks.0.norm1", "module_output"),
        ("unet.down_blocks.0.attentions.0.transformer_blocks.0.ff.net.0.proj", "module_output"),
        ("unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q", "module_output"),
        ("unet.add_embedding.linear_1", "module_output"),
        ("text_encoder.text_model.encoder.layers.0.self_attn", "module_output"),
        ("vae.decoder.mid_block", "module_output"),
        ("denoiser.mid_block.response", "image"),
    ]
    for module_path, stream in rejected_sites:
        assert not is_architectural_site(module_path, stream), (module_path, stream)

    planted_region = load_fixture("fixture:shapes").metadata["planted_region"]
    assert is_architectural_site(
        planted_region["module"],
        planted_region["stream"],
        backend="fixture",
        planted=planted_region,
    )
    assert not is_architectural_site(
        planted_region["module"],
        "other_stream",
        backend="fixture",
        planted=planted_region,
    )

    # Synthetic UNet/DiT run with 9 architectural sites + >1000 noise leaf modules.
    arch_vector_sites = [
        ("down_blocks.0", "down_blocks.0", "spatial"),
        ("mid_block", "mid_block", "spatial"),
        ("up_blocks.0", "up_blocks.0", "spatial"),
        ("up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k", "up_blocks.0", "text_key"),
        ("text_encoder", "text_encoder", "text_conditioning.content"),
        ("unet", "unet", "model_prediction"),
        ("transformer_blocks.0", "transformer_blocks.0", "image_tokens"),
        ("single_transformer_blocks.0.attn", "single_transformer_blocks.0", "joint_attention"),
    ]
    noise_leaves = []
    for i in range(175):
        noise_leaves.extend(
            [
                (f"unet.down_blocks.0.resnets.{i}.SiLU", "down_blocks.0", "module_output"),
                (f"unet.down_blocks.0.resnets.{i}.GroupNorm", "down_blocks.0", "module_output"),
                (f"unet.down_blocks.0.resnets.{i}.Conv2d", "down_blocks.0", "module_output"),
                (f"unet.up_blocks.0.attentions.{i}.transformer_blocks.0.norm1", "up_blocks.0", "module_output"),
                (f"unet.up_blocks.0.attentions.{i}.transformer_blocks.0.ff.net.0.proj", "up_blocks.0", "module_output"),
                (f"unet.up_blocks.0.resnets.{i}.conv1", "up_blocks.0", "module_output"),
            ]
        )
    assert len(noise_leaves) > 1000

    cases = paired_cases(n=32)
    for row in cases:
        sign = 1.0 if row["role"] == "target" else -1.0
        regions = []
        for mod, blk, strm in arch_vector_sites:
            is_signal = mod == "up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k"
            vec = [sign, -sign] if is_signal else [1.0, 0.0]
            regions.append(
                {
                    "module": mod,
                    "block": blk,
                    "stream": strm,
                    "noise_interval": "middle",
                    "mean": 0.0,
                    "rms": 1.0,
                    "directional": vec,
                    "directional_layout": "two-channel test",
                }
            )
        # Scalar-only architectural site (no directional): retained in regions under architectural scope.
        regions.append(
            {
                "module": "unet.encoder_hid_proj",
                "block": "encoder_hid_proj",
                "stream": "text_conditioning",
                "noise_interval": "middle",
                "mean": 4.0 if row["role"] == "target" else 0.0,
                "rms": 2.0,
            }
        )
        for mod, blk, strm in noise_leaves:
            regions.append(
                {
                    "module": mod,
                    "block": blk,
                    "stream": strm,
                    "noise_interval": "middle",
                    "mean": 0.5,
                    "rms": 0.5,
                    "directional": [1.0, 0.0],
                    "directional_layout": "two-channel test",
                }
            )
        row["regions"] = regions

    scoped = compare_runs(cases, hypothesis_scope="architectural")
    assert scoped == compare_runs(list(reversed(cases)), hypothesis_scope="architectural")
    assert scoped["method"]["hypothesis_scope"] == "architectural"
    # 1 scalar-only architectural site (unet.encoder_hid_proj) + 8 directional architectural sites = 9
    assert len(scoped["regions"]) == 1
    assert scoped["regions"][0]["module"] == "unet.encoder_hid_proj"
    assert scoped["regions"][0]["evidence"] == "Associated region"
    assert len(scoped["subspaces"]) == len(arch_vector_sites)
    assert scoped["method"]["holm_hypotheses"] == len(arch_vector_sites) + 1
    assert any(
        r["module"] == "unet" and r["stream"] == "model_prediction"
        for r in scoped["subspaces"]
    )
    hit = next(
        r
        for r in scoped["subspaces"]
        if r["module"] == "up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k"
    )
    assert hit["evidence"] == "Associated subspace"
    assert scoped["provisional_subspaces"] == []

    # Backward-compatible hypothesis_scope="all" keeps every leaf and scalar row.
    unscoped = compare_runs(cases, hypothesis_scope="all")
    assert unscoped["method"]["hypothesis_scope"] == "all"
    expected_total_sites = len(arch_vector_sites) + 1 + len(noise_leaves)
    assert len(unscoped["regions"]) == expected_total_sites
    assert len(unscoped["subspaces"]) == len(arch_vector_sites) + len(noise_leaves)
    assert unscoped["method"]["holm_hypotheses"] == len(unscoped["regions"]) + len(unscoped["subspaces"])

    # Fixture backend / planted site preserves scalar rows even when directional is present.
    fixture_cases = paired_cases(n=32)
    for row in fixture_cases:
        val = 4.0 if row["role"] == "target" else 0.0
        row["regions"] = [
            {
                "module": planted_region["module"],
                "block": planted_region["block"],
                "stream": planted_region["stream"],
                "noise_interval": planted_region["noise_interval"],
                "mean": val,
                "rms": 1.0,
                "directional": [1.0, -1.0] if row["role"] == "target" else [-1.0, 1.0],
                "directional_layout": "fixture test",
            },
            {
                "module": "unet.mid_block",
                "block": "mid_block",
                "stream": "spatial",
                "noise_interval": "middle",
                "mean": 1.0,
                "rms": 1.0,
                "directional": [1.0, 0.0],
                "directional_layout": "fixture test",
            },
            {
                "module": "denoiser.down_blocks.0.Tanh",
                "block": "down_blocks.0",
                "stream": "image",
                "noise_interval": "middle",
                "mean": 1.0,
                "rms": 1.0,
            },
        ]
    fixture_report = compare_runs(
        fixture_cases,
        hypothesis_scope="architectural",
        backend="fixture",
        planted=planted_region,
    )
    assert {r["module"] for r in fixture_report["regions"]} == {
        planted_region["module"],
        "unet.mid_block",
    }
    assert next(
        r for r in fixture_report["regions"] if r["module"] == planted_region["module"]
    )["evidence"] == "Associated region"
    assert {r["module"] for r in fixture_report["subspaces"]} == {
        planted_region["module"],
        "unet.mid_block",
    }

    # Planted site preserves scalar rows even when backend != "fixture", while non-planted
    # architectural sites with directional are still deduplicated.
    planted_only_report = compare_runs(
        fixture_cases,
        hypothesis_scope="architectural",
        backend="unet",
        planted=planted_region,
    )
    assert [r["module"] for r in planted_only_report["regions"]] == [planted_region["module"]]
    assert {r["module"] for r in planted_only_report["subspaces"]} == {
        planted_region["module"],
        "unet.mid_block",
    }

    with pytest.raises(ValueError, match="hypothesis_scope"):
        compare_runs(cases, hypothesis_scope="invalid")


def test_conflicting_non_proxy_review_origin_fails_closed():
    from diffinspect.comparison import FORMAL_REVIEW_ORIGINS, _exclusion, _review_origin

    cases = paired_cases()
    conflict_human_runtime = case("conflict-hr", "target", value=4.0)
    conflict_human_runtime["review_origin"] = "runtime_decision"
    conflict_human_runtime["review"] = {
        "outcomes": ["learned_visual_redaction"],
        "source": "human oracle",
        "review_origin": "human_or_manifest",
    }

    conflict_fixture_human = case("conflict-fh", "target", value=4.0)
    conflict_fixture_human["review_origin"] = "human_or_manifest"
    conflict_fixture_human["review"] = {
        "outcomes": ["learned_visual_redaction"],
        "source": "fixture oracle",
        "review_origin": "fixture_oracle",
    }

    proxy_mismatch = case("proxy-mix", "target", value=4.0)
    proxy_mismatch["review_origin"] = "human_or_manifest"
    proxy_mismatch["review"] = {
        "outcomes": ["learned_visual_redaction"],
        "source": "clip-margin proxy",
        "review_origin": "automated_proxy",
    }

    assert _review_origin(conflict_human_runtime) == "conflicting_review_origin"
    assert _review_origin(conflict_fixture_human) == "conflicting_review_origin"
    assert "conflicting_review_origin" not in FORMAL_REVIEW_ORIGINS
    assert _exclusion(conflict_human_runtime) == "unverified or unrecognized review origin"
    assert _exclusion(conflict_fixture_human) == "unverified or unrecognized review origin"
    assert _exclusion(conflict_human_runtime, allow_proxy=True) == "not an automated proxy review"
    assert _review_origin(proxy_mismatch) == "automated_proxy"

    report = compare_runs(cases + [conflict_human_runtime, conflict_fixture_human])
    assert "conflict-hr-target-0" in report["eligibility"]["excluded_cases"]
    assert "conflict-fh-target-0" in report["eligibility"]["excluded_cases"]
    assert report["provisional_subspaces"] == []
