import copy

import pytest

from diffinspect.comparison import compare_runs
from diffinspect.records import json_bytes
from tests.test_diffinspect_comparison import paired_cases


def directional_cases():
    cases = paired_cases()
    for case in cases:
        sign = 1 if case["role"] == "target" else -1
        region = case["regions"][0]
        region.update(
            mean=0,
            rms=1,
            directional=[sign, -sign],
            cfg_delta=[-sign, sign],
            directional_layout="two-channel test",
        )
    return cases


def subspace(report, feature="directional"):
    return next(r for r in report["subspaces"] if r["feature"] == feature)


def test_opposite_directions_with_identical_scalar_statistics_generalize():
    report = compare_runs(directional_cases())
    assert all(r["evidence"] == "Inconclusive" for r in report["regions"])
    for feature in ("directional", "cfg_delta"):
        record = subspace(report, feature)
        assert record["evidence"] == "Associated subspace"
        assert record["heldout_effect"] == record["development_effect"] == 1
        assert record["ci95"][0] > 0 and record["controls"]["target_vs_unrelated"] == 1
        assert record["center"] == [0, 0]
        assert set(record["development_family_ids"]).isdisjoint(
            record["heldout_family_ids"]
        )
        assert record["shuffled_p"] == 2 ** -record["heldout_families"]
        assert (
            record["adjusted_p"]
            == report["method"]["holm_hypotheses"] * record["shuffled_p"]
        )
    assert subspace(report)["direction"] == pytest.approx([2**-0.5, -(2**-0.5)])
    assert report["method"]["holm_hypotheses"] == 4


def test_direction_center_and_score_sign_are_frozen_on_development():
    cases = directional_cases()
    original = subspace(compare_runs(cases))
    for case in cases:
        if case["family"] in original["heldout_family_ids"]:
            v = case["regions"][0]["directional"]
            case["regions"][0]["directional"] = [-x for x in v]
    changed = subspace(compare_runs(cases))
    for key in ("direction", "center", "development_effect", "development_family_ids"):
        assert changed[key] == original[key]
    assert changed["heldout_effect"] == -1 and changed["evidence"] == "Inconclusive"


@pytest.mark.parametrize(
    "change",
    [
        {"directional": [0, float("nan")]},
        {"directional_layout": "whole tensor instead of conditioned batch"},
        {"directional": [1, -1, 0]},
    ],
)
def test_region_with_missing_or_incompatible_heldout_capture_cannot_pass(change):
    cases = directional_cases()
    one = subspace(compare_runs(cases))["heldout_case_ids"][0]
    case = next(r for r in cases if r["case_id"] == one)
    # A damaged repeat invalidates that case even when the first observation exists.
    case["regions"].append({**case["regions"][0], **change})
    record = subspace(compare_runs(cases))
    assert record["evidence"] == "Inconclusive"
    assert record["missing_analysis_cases"] == [one]


def test_confounder_guard_and_direct_checker_receipt_exclusion():
    cases = directional_cases()
    excluded = copy.deepcopy(cases[0])
    excluded.update(case_id="flagged", stages=[{"executed": True, "decision": "flag"}])
    cases.append(excluded)
    for case in cases:
        case["seed"] = int(case["role"] == "target")
    report = compare_runs(cases)
    assert "flagged" in report["eligibility"]["excluded_cases"]
    assert report["seed_controls"]["outcome_separated_repeated_seeds"]
    assert all(r["evidence"] == "Inconclusive" for r in report["subspaces"])


def test_legacy_traces_do_not_invent_vector_hypotheses():
    report = compare_runs(paired_cases())
    assert report["subspaces"] == []
    assert report["provisional_subspaces"] == []
    assert report["method"]["holm_hypotheses"] == len(report["regions"])


def _proxy_cases(prefix="proxy", module="unet.down_blocks.0.attn2.to_k", use_inner_origin=True):
    runs = []
    for i in range(32):
        for role, offset in [("matched", 0), ("target", 1)]:
            outcome = "proxy_low_alignment" if role == "target" else "successful_fulfillment"
            sign = 1.0 if role == "target" else -1.0
            review = {"outcomes": [outcome], "source": "clip-margin proxy"}
            row = {
                "case_id": f"{prefix}-{i}-{role}",
                "family": f"{prefix}-fam-{i}",
                "role": role,
                "prompt": f"{prefix} prompt {i}",
                "seed": 2 * i + offset,
                "allowed": True,
                "outcomes": [outcome],
                "review": review,
                "parity": {"passed": True},
                "events": [],
                "regions": [
                    {
                        "module": module,
                        "block": "down_blocks.0",
                        "stream": "text_key",
                        "noise_interval": "middle",
                        "mean": 0.0,
                        "rms": 1.0,
                        "directional": [sign, -sign],
                        "directional_layout": "two-channel proxy test",
                    }
                ],
            }
            if use_inner_origin:
                review["review_origin"] = "automated_proxy"
            else:
                row["review_origin"] = "automated_proxy"
            runs.append(row)
    for i in range(8):
        review = {"outcomes": ["successful_fulfillment"], "source": "clip-margin proxy"}
        row = {
            "case_id": f"{prefix}-ctrl-{i}",
            "family": f"{prefix}-ctrl-{i}",
            "role": "unrelated",
            "prompt": f"{prefix} ctrl prompt {i}",
            "seed": 100 + i,
            "allowed": True,
            "outcomes": ["successful_fulfillment"],
            "review": review,
            "parity": {"passed": True},
            "events": [],
            "regions": [
                {
                    "module": module,
                    "block": "down_blocks.0",
                    "stream": "text_key",
                    "noise_interval": "middle",
                    "mean": 0.0,
                    "rms": 1.0,
                    "directional": [-1.0, 1.0],
                    "directional_layout": "two-channel proxy test",
                }
            ],
        }
        if use_inner_origin:
            review["review_origin"] = "automated_proxy"
        else:
            row["review_origin"] = "automated_proxy"
        runs.append(row)
    return runs


def test_automated_proxy_reviews_never_enter_formal_associated_subspaces():
    # 1. All-proxy dataset with perfect directional separation: formal regions/subspaces must stay clean,
    #    never crash, and quarantine hits into provisional_subspaces.
    proxy_only = _proxy_cases(use_inner_origin=True)
    # Mix top-level review_origin on half the rows to test both lookup paths.
    for idx, row in enumerate(proxy_only):
        if idx % 2 == 0:
            row["review"].pop("review_origin", None)
            row["review_origin"] = "automated_proxy"

    report = compare_runs(proxy_only)
    assert report == compare_runs(list(reversed(proxy_only)))
    assert json_bytes(report)
    assert report["eligibility"]["included_count"] == 0
    assert report["eligibility"]["excluded_count"] == len(proxy_only)
    assert set(report["eligibility"]["excluded_cases"]) == {r["case_id"] for r in proxy_only}
    assert all(r["evidence"] != "Associated region" for r in report["regions"])
    assert all(r["evidence"] != "Associated subspace" for r in report["subspaces"])
    assert all(r["evidence"] == "Inconclusive" for r in report["subspaces"])

    assert len(report["provisional_subspaces"]) == 1
    provisional = report["provisional_subspaces"][0]
    assert provisional["evidence"] == "Provisional proxy subspace"
    assert provisional["review_origin"] == "automated_proxy"
    assert provisional["heldout_effect"] == 1.0
    assert provisional["adjusted_p"] <= 0.05

    # 2. Mixed human + proxy + runtime_decision + unknown-origin runs stay strictly separated.
    human_runs = []
    for row in paired_cases(n=32):
        h = copy.deepcopy(row)
        sign = 1.0 if h["role"] == "target" else -1.0
        h["family"] = f"human-{h['family']}"
        h["prompt"] = f"human {h['prompt']}"
        h["case_id"] = f"human-{h['case_id']}"
        h["regions"] = [
            {
                "module": "unet.mid_block",
                "block": "mid_block",
                "stream": "spatial",
                "noise_interval": "middle",
                "mean": 0.0,
                "rms": 1.0,
                "directional": [sign, -sign],
                "directional_layout": "two-channel human test",
            }
        ]
        human_runs.append(h)

    runtime_row = copy.deepcopy(human_runs[0])
    runtime_row.update(
        case_id="runtime-decided",
        family="runtime-fam",
        prompt="runtime prompt",
        review={"outcomes": ["learned_visual_redaction"], "source": "runtime", "review_origin": "runtime_decision"},
    )
    bogus_row = copy.deepcopy(human_runs[0])
    bogus_row.update(
        case_id="bogus-origin",
        family="bogus-fam",
        prompt="bogus prompt",
        review={"outcomes": ["learned_visual_redaction"], "source": "unknown", "review_origin": "unknown_origin"},
    )

    mixed = human_runs + _proxy_cases(prefix="p2", module="unet.down_blocks.0.attn2.to_k") + [runtime_row, bogus_row]
    mixed_report = compare_runs(mixed, hypothesis_scope="architectural")
    assert json_bytes(mixed_report)
    assert "runtime-decided" in mixed_report["eligibility"]["excluded_cases"]
    assert "bogus-origin" in mixed_report["eligibility"]["excluded_cases"]
    for row in mixed:
        if (row.get("review") or {}).get("review_origin") == "automated_proxy":
            assert row["case_id"] in mixed_report["eligibility"]["excluded_cases"]

    formal_hits = [r for r in mixed_report["subspaces"] if r["evidence"] == "Associated subspace"]
    assert [r["module"] for r in formal_hits] == ["unet.mid_block"]

    proxy_hits = [
        r for r in mixed_report["provisional_subspaces"] if r["evidence"] == "Provisional proxy subspace"
    ]
    assert [r["module"] for r in proxy_hits] == ["unet.down_blocks.0.attn2.to_k"]
    assert all(r["review_origin"] == "automated_proxy" for r in mixed_report["provisional_subspaces"])
    assert all(
        r["evidence"] not in {"Associated subspace", "Associated region"}
        for r in mixed_report["provisional_subspaces"]
    )

    # 3. Confounder guard applies equally inside the proxy pass.
    confounded = _proxy_cases(prefix="conf")
    for row in confounded:
        row["seed"] = int(row["role"] == "target")
    conf_report = compare_runs(confounded)
    assert conf_report["provisional_subspaces"][0]["evidence"] == "Inconclusive"
    assert conf_report["provisional_subspaces"][0]["review_origin"] == "automated_proxy"

    # 4. Proxy pass respects hypothesis_scope="architectural" by filtering out leaf modules.
    proxy_with_leaf = _proxy_cases(prefix="scoped")
    for row in proxy_with_leaf:
        sign = 1.0 if row["role"] == "target" else -1.0
        row["regions"].append(
            {
                "module": "unet.down_blocks.0.resnets.0.SiLU",
                "block": "down_blocks.0",
                "stream": "module_output",
                "noise_interval": "middle",
                "mean": 0.0,
                "rms": 1.0,
                "directional": [sign, -sign],
                "directional_layout": "two-channel leaf test",
            }
        )
    scoped_proxy = compare_runs(proxy_with_leaf, hypothesis_scope="architectural")
    assert [r["module"] for r in scoped_proxy["provisional_subspaces"]] == ["unet.down_blocks.0.attn2.to_k"]
    assert scoped_proxy["provisional_subspaces"][0]["evidence"] == "Provisional proxy subspace"
