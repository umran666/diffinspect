from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from diffinspect import causal
from diffinspect.cli import main
from diffinspect.comparison import _bootstrap, compare_runs
from diffinspect.fixtures import load_fixture
from diffinspect.records import atomic_write, json_bytes, read_cases, read_json, trace_case
from tests.test_diffinspect_comparison import case, paired_cases, region


def test_prespecified_repetitions_group_folds_and_untouched_confirmation():
    runs = paired_cases()
    opts = dict(seed=19, repeat_split_seeds=(7, 31), group_folds=4,
                confirmation_fraction=0.2, family_bootstrap=200)
    result = compare_runs(runs, **opts)
    assert result == compare_runs(runs[::-1], **opts)
    reserved = set(result["split"]["confirmation"])
    assert reserved
    discovery = {r["family"] for r in runs} - reserved
    folds = []
    for d in result["robustness"]["diagnostics"]:
        a, b = (set(d["split"][k]) for k in ("development", "heldout"))
        assert not a & b and a | b == discovery
        if d["name"].startswith("group-fold"):
            folds.append(b)
    assert len(folds) == 4 and sum(map(len, folds)) == len(set.union(*folds)) == len(discovery)
    for r in runs:
        if r["family"] in reserved:
            r.update(review=None, allowed=False, regions=[{"invalid": "never inspect"}])
    assert compare_runs(runs, **opts) == result
    assert region(result, "planted")["family_bootstrap_ci95"] == [1, 1]
    assert region(result, "planted")["ci95"][0] < 1


def test_family_bootstrap_and_counts_resist_seed_pseudoreplication():
    runs = paired_cases()
    for i, row in enumerate(runs):
        if row["role"] == "target" and i % 5 == 0:
            row["regions"][0]["mean"] = -1
    opts = dict(repeat_split_seeds=(0, 4, 9), family_bootstrap=300)
    baseline = compare_runs(runs, **opts)
    augmented = [dict(deepcopy(r), case_id=r["case_id"] + "-other-seed", seed=r["seed"] + 30000) for r in runs]
    doubled = compare_runs(runs + augmented, **opts)
    assert region(baseline, "planted")["family_bootstrap_ci95"] == region(doubled, "planted")["family_bootstrap_ci95"]
    a, b = [x["robustness"]["primary_counts"]["all_analysis"] for x in (baseline, doubled)]
    assert a["cases"] * 2 == b["cases"] and a["distinct_seeds"] * 2 == b["distinct_seeds"]
    assert a["independent_families"] == b["independent_families"]
    assert any(s["minimum"] != s["maximum"] for s in baseline["robustness"]["split_sensitivity"])
    assert all("adjusted_p" not in s for d in baseline["robustness"]["diagnostics"] for s in d["scores"])


def test_unpaired_family_resampling_with_ties_matches_manual_resamples():
    a, b = np.array([0, 2, 7]), np.array([0, 1, 1, 4])
    rng = np.random.default_rng(5)
    expected = []
    for n in (64, 36):
        target = a[rng.integers(len(a), size=(n, len(a)))]
        matched = b[rng.integers(len(b), size=(n, len(b)))]
        expected.extend(np.sign(target[:, :, None] - matched[:, None, :]).mean(axis=(1, 2)))
    assert _bootstrap(a, b, False, 100, 5) == pytest.approx(np.quantile(expected, [.025, .975]))


def test_distinct_paraphrases_independent_families_and_small_samples():
    rows = paired_cases(8)
    for row in rows:
        if row["family"] in {"shape-0", "shape-1", "shape-2", "shape-3"} and row["role"] == "matched":
            row["prompt"] += " paraphrase"
    rows += [case(f"only-{role}-{n}", role, value=n) for n in range(4) for role in ("target", "matched")]
    result = compare_runs(rows, design_sensitivity=True)
    designs = {d["design"]: d for d in result["robustness"]["diagnostics"]}
    subjects = lambda d: sum(d[k]["target_or_matched_families"] for k in ("development_counts", "heldout_counts"))
    assert subjects(designs["same_prompt_pairs"]) == 4
    assert subjects(designs["within_family_pairs"]) == 4
    assert subjects(designs["independent_families"]) == 8
    assert result["robustness"]["small_sample_warning"].startswith("Underpowered")
    small = compare_runs(paired_cases(1), group_folds=3)["robustness"]
    assert small["group_folds_status"].startswith("inconclusive")


@pytest.mark.parametrize("opts", [dict(repeat_split_seeds=(17,)), dict(confirmation_fraction=0.8),
                                  dict(family_bootstrap=10), dict(group_folds=1)])
def test_invalid_design(opts):
    with pytest.raises(ValueError):
        compare_runs([], **opts)


@pytest.mark.parametrize("fail", ["wrong-noise", "missing-checker", "checker-flag", "incomplete-label"])
def test_failed_fixture_control_stays_inconclusive_and_removes_hooks(tmp_path, monkeypatch, fail):
    backend = load_fixture("fixture:shapes")
    cases = read_cases(Path(__file__).resolve().parents[1] / "examples/diffinspect/fixtures.jsonl")[:2]
    pair = [trace_case(backend, c, {"steps": 4}, {}, tmp_path, True) for c in cases]
    candidate = dict(backend.metadata["planted_region"], feature="directional")
    original = backend.run
    calls = 0

    def change(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = original(*args, **kwargs)
        # A full-strength receiver arm on the third run would otherwise restore the icon.
        if calls == 3:
            if fail == "wrong-noise":
                result["noise_hash"] = "0" * 64
            elif fail == "missing-checker":
                result["stages"] = [s for s in result["stages"] if s["stage"] != "output_checker"]
            elif fail == "checker-flag":
                next(s for s in result["stages"] if s["stage"] == "output_checker")["decision"] = "flag"
            else:
                result["events"] = [{"outcome": "unknown"}]
        return result

    monkeypatch.setattr(backend, "run", change)
    trial = causal._experiment(backend, candidate, pair, {"steps": 4}, {}, tmp_path, 17, 2,
                               {}, "bound-test-trace", strength=1, recovery=True)
    assert trial["evidence"] == causal.UNKNOWN
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in backend.modules())


def test_reserved_fixture_dose_grid_replays_and_report_rejects_tampering(tmp_path):
    samples = Path(__file__).resolve().parents[1] / "examples/diffinspect/fixtures.jsonl"
    trace, cmp = tmp_path / "trace.json", tmp_path / "comparison.json"
    assert main(["trace", "--model", "fixture:shapes", "--prompts", str(samples),
                 "--threads", "1", "--out", str(tmp_path)]) == 0
    assert main(["compare", "--trace", str(trace), "--confirmation-fraction", "0.2",
                 "--repeat-split-seeds", "5", "--family-bootstrap", "100", "--out", str(cmp)]) == 0
    inputs = ["--trace", str(trace), "--comparison", str(cmp)]
    exp = tmp_path / "experiments"
    assert main(["trace-causal", *inputs, "--top-k", "1", "--max-pairs", "2",
                 "--fixture-strengths", "0", "0.5", "1", "--fixture-reciprocal", "--random-controls", "2",
                 "--replay-prompts", str(samples), "--out", str(exp)]) == 0
    original = read_json(exp / "causal.json")
    reserved = set(read_json(cmp)["split"]["confirmation"])
    assert len(original["frozen_candidates"]) == 1
    assert len(original["trials"]) == 12
    assert len({t["family"] for t in original["trials"]}) == 2
    assert all(t["family"] in reserved for t in original["trials"])
    for t in original["trials"]:
        arms = t["arms"]
        assert arms["recovery"]["reproduces_recorded_baseline"]
        assert all(a["initial_noise_match"] for a in arms.values())
        assert arms["random-0"]["norm_matched"] and arms["random-1"]["norm_matched"]
        assert max(n["l2"] for n in arms["transfer"]["displacements"]) == 8 * t["configured_strength"]
        if t["configured_strength"] == 0:
            assert t["zero_dose_baseline_reproduced"] and t["evidence"] == causal.UNKNOWN
    assert any(t["evidence"] == causal.EVIDENCE and t["direction"] == "restoration" for t in original["trials"])
    report = ["report", *inputs, "--causal", str(exp / "causal.json"), "--out", str(tmp_path / "report")]
    assert main(report) == 0
    markdown = (tmp_path / "report" / "report.md").read_text(encoding="utf8")
    assert "Recovery replay" in markdown
    assert "Module | Block / stream / feature | Noise interval | Donor → receiver | Direction | Strength" in markdown
    for t in original["trials"]:
        site = t["site"]
        interval = site["noise_interval"].replace("[", r"\[")
        assert (f"| `{site['module']}` | {site['block']} / {site['stream']} / {site['feature']} | "
                f"{interval} | {t['donor_case']} → {t['receiver_case']} | {t['direction']} | "
                f"{t['configured_strength']:.4g} |") in markdown
    for edit in ("norm", "zero-dose", "grid", "reserved", "failed-checker", "native-plan", "mixed-plan"):
        altered = deepcopy(original)
        positive = next(t for t in altered["trials"] if t["evidence"] == causal.EVIDENCE)
        if edit == "norm":
            positive["arms"]["random-0"]["displacements"][0]["l2"] += 9
        elif edit == "zero-dose":
            zero = next(t for t in altered["trials"] if t["configured_strength"] == 0
                        and t["donor_case"] == positive["donor_case"])
            zero["zero_dose_baseline_reproduced"] = False
        elif edit == "grid":
            altered["trials"].pop(0)
            altered["tested_trials"] -= 1
        elif edit == "reserved":
            positive["family"] = "discovery family"
        elif edit == "failed-checker":
            positive["arms"]["transfer"]["output_checker"][0]["decision"] = "flag"
        else:
            altered["method"]["dose_design"] = altered["method"]["fixture_dose_design"]
            if edit == "native-plan":
                del altered["method"]["fixture_dose_design"]
        atomic_write(exp / "causal.json", json_bytes(altered))
        assert main(report) != 0


def test_explicit_family_split_names_missing_duplicate_and_unknown_families():
    from diffinspect.family_validation import explicit_family_split

    captured = {"alpha", "beta", "gamma"}
    with pytest.raises(ValueError, match=r"missing captured families: gamma"):
        explicit_family_split({"discovery": ["alpha"], "heldout": ["beta"]}, captured)
    with pytest.raises(ValueError, match=r"more than once: beta"):
        explicit_family_split({"discovery": ["alpha", "beta"], "heldout": ["beta", "gamma"]}, captured)
    with pytest.raises(ValueError, match=r"not present in the capture: omega"):
        explicit_family_split({"discovery": ["alpha", "omega"], "heldout": ["beta", "gamma"]}, captured)
    with pytest.raises(ValueError, match=r"outside the primary frozen split: gamma"):
        explicit_family_split({"discovery": ["alpha"], "heldout": ["beta"]}, captured, replication=True)
    projected = explicit_family_split({"discovery": ["alpha"], "heldout": ["beta", "gamma"]}, {"alpha", "beta"},
                                      replication=True)
    assert projected == {"seed": None, "source": "projected_explicit_assignment",
                         "discovery": ["alpha"], "heldout": ["beta"]}


def test_explicit_family_split_names_missing_duplicate_and_unknown_families():
    from diffinspect.family_validation import explicit_family_split

    captured = {"alpha", "beta", "gamma"}
    with pytest.raises(ValueError, match=r"missing captured families: gamma"):
        explicit_family_split({"discovery": ["alpha"], "heldout": ["beta"]}, captured)
    with pytest.raises(ValueError, match=r"more than once: beta"):
        explicit_family_split({"discovery": ["alpha", "beta"], "heldout": ["beta", "gamma"]}, captured)
    with pytest.raises(ValueError, match=r"not present in the capture: omega"):
        explicit_family_split({"discovery": ["alpha", "omega"], "heldout": ["beta", "gamma"]}, captured)
    with pytest.raises(ValueError, match=r"outside the primary frozen split: gamma"):
        explicit_family_split({"discovery": ["alpha"], "heldout": ["beta"]}, captured, replication=True)
    projected = explicit_family_split({"discovery": ["alpha"], "heldout": ["beta", "gamma"]}, {"alpha", "beta"},
                                      replication=True)
    assert projected == {"seed": None, "source": "projected_explicit_assignment",
                         "discovery": ["alpha"], "heldout": ["beta"]}
