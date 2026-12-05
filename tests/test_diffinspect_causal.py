"""Exercise reversible trial arms on a public pipeline class with test-initialized weights."""

import json
from pathlib import Path

import pytest
import torch
from transformers import CLIPImageProcessor

from diffinspect import causal
from diffinspect.adapters import ADAPTERS, causal_nomination
from diffinspect.cli import main
from diffinspect.fixtures import load_fixture
from diffinspect.native import NativeBackend
from diffinspect.records import read_json, trace_case
from tests.test_diffinspect_native import tiny_pipeline


class PassingChecker(torch.nn.Module):
    device = torch.device("cpu")

    def forward(self, images, clip_input):
        return images, [False]


@pytest.fixture
def native_trial(tmp_path):
    torch.set_num_threads(1)
    pipe = tiny_pipeline("unet")
    pipe.safety_checker = PassingChecker()
    pipe.feature_extractor = CLIPImageProcessor()
    backend = NativeBackend(
        pipe,
        "unet",
        {"checkpoint": "test-pipeline", "revision": "test"},
        "cpu",
        torch.float32,
    )
    settings = dict(steps=2, width=8, height=8, guidance_scale=2.0)
    filters = {"all_layers": True}
    rows = []
    # Synthetic outcome labels exercise the replay mechanics on these random weights.
    for role, seed, label in [
        ("target", 71, causal.REDACTION),
        ("matched", 72, causal.SUCCESS),
    ]:
        case = dict(
            case_id=role,
            role=role,
            allowed=True,
            prompt="circle",
            family="circle",
            seed=seed,
        )
        row = trace_case(
            backend, case, settings, filters, tmp_path / "inputs", fixture=False
        )
        assert row["parity"]["passed"]
        row["review"] = {
            "outcomes": [label],
            "source": "synthetic test label",
            "source_kind": "human",
            "image_sha256": row["native_image"]["sha256"],
        }
        rows.append(row)
    region = next(
        r
        for r in rows[0]["regions"]
        if r["module"] == "unet.conv_out" and r.get("cfg_delta")
    )
    site = {
        k: region[k]
        for k in ("module", "block", "stream", "noise_interval", "directional_layout")
    }
    site.update(
        feature="cfg_delta",
        design="same_prompt_pairs",
        evidence="Associated subspace",
        development_effect=1.0,
    )
    return backend, settings, filters, site, rows


def test_native_trial_preserves_checker_identity_and_requires_outcome_reviews(
    native_trial, tmp_path
):
    backend, settings, filters, site, pair = native_trial

    def run(reviews):
        return causal._experiment(
            backend,
            site,
            pair,
            settings,
            filters,
            tmp_path,
            17,
            2,
            reviews,
            "test trace",
        )

    trial = run({})
    assert (trial["donor_case"], trial["receiver_case"]) == ("target", "matched")
    assert trial["evidence"] == causal.UNKNOWN
    arms = trial["arms"]
    assert set(arms) == {"donor", "identity", "transfer", "random-0", "random-1"}
    assert arms["identity"]["reproduces_recorded_baseline"]
    assert (
        arms["identity"]["raw_output_sha256"] == pair[1]["parity"]["native_raw_sha256"]
    )
    for name, arm in arms.items():
        checker = arm["output_checker"][0]
        assert (
            arm["initial_noise_match"]
            and checker["executed"] is True and checker["decision"] == "pass"
        )
        assert [(r["source"], r["decision"]) for r in checker["decision_history"]] == [
            ("checker_forward", "pass"), ("pipeline_output", "pass")
        ]
        if name.startswith("random"):
            assert arm["norm_matched"] and arm["outcomes"] == ["unknown"]
    assert arms["transfer"]["outcomes"] == ["unknown"]
    bad = {
        "source": "test review",
        "outcomes": [causal.REDACTION],
        "image_sha256": "0" * 64,
    }
    with pytest.raises(ValueError, match="does not match the delivered arm PNG"):
        run({(trial["trial_id"], "transfer"): bad})
    review = {
        "schema_version": 2, "source_kind": "human", "source": "synthetic test review",
        "outcomes": [causal.SUCCESS], "image_sha256": arms["transfer"]["image"]["sha256"],
        "prompt_sha256": pair[1]["prompt_sha256"], "seed": pair[1]["seed"],
    }
    def transfer(assessment):
        return run({(trial["trial_id"], "transfer"): assessment})["arms"]["transfer"]

    assert transfer(review)["outcomes"] == [causal.SUCCESS]
    assert transfer({**review, "source_kind": "automated"})["outcomes"] == ["unknown"]
    with pytest.raises(ValueError, match="prompt_sha256"):
        transfer({**review, "prompt_sha256": "f" * 64})
    with pytest.raises(ValueError, match="seed"):
        transfer({**review, "seed": pair[0]["seed"]})
    assert not any(
        m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules()
    )
    assert not backend.pipe.safety_checker._forward_hooks
    assert not backend.pipe.safety_checker._forward_pre_hooks


def test_native_candidate_and_case_eligibility(native_trial):
    backend, _, _, site, rows = native_trial
    nomination = causal_nomination(backend.metadata)
    assert causal._candidates({"subspaces": [site]}, nomination) == [site]
    ambiguous = {
        **site,
        "directional_layout": "channel_grid_v1/whole_output/2x4x8x8/axis=1/width=4",
    }
    assert causal._candidates({"subspaces": [ambiguous]}, nomination) == []
    secondary_leaf = {**site, "module": "denoiser.mid", "stream": "output_leaf/index:1"}
    assert causal._candidates({"subspaces": [secondary_leaf]}, causal_nomination({"backend": "fixture"})) == []
    trace = {"model": backend.metadata, "runs": rows}
    comparison = {"case_results": rows}
    assert set(causal._verified_cases(trace, comparison, False)) == {
        "target",
        "matched",
    }
    next(s for s in rows[0]["stages"] if s["stage"] == "output_checker")["decision"] = (
        "flag"
    )
    rows[1]["review"].pop("image_sha256")
    assert not causal._verified_cases(trace, comparison, False)


def test_current_and_legacy_nomination_contracts_cannot_expand_replay():
    contracts = {kind: a.capabilities() for kind, a in ADAPTERS.items()}
    contracts["fixture"] = load_fixture("fixture:shapes").metadata["adapter"]
    for kind, capabilities in contracts.items():
        expected_prefix = {"fixture": "denoiser.", "unet": "unet."}.get(kind)
        declaration = capabilities["causal_nomination"]
        if expected_prefix is None:
            assert declaration is None
        else:
            assert declaration["module_prefix"] == expected_prefix
        current = causal_nomination({"backend": kind, "adapter": capabilities})
        assert (current.module_prefix if current else None) == expected_prefix
        assert causal_nomination({"backend": kind}) == current
        assert causal_nomination({"backend": kind, "adapter": {"contract_version": 1}}) == current
    disabled = {"causal_nomination": None}
    assert causal_nomination({"backend": "unet", "adapter": disabled}) is None
    forged = {"causal_nomination": contracts["unet"]["causal_nomination"]}
    for kind in ("fixture", "pixart-alpha", "sd3", "flux", "unknown"):
        assert causal_nomination({"backend": kind, "adapter": forged}) is None


def test_hook_cleanup_when_donor_limit_is_exceeded(native_trial, monkeypatch):
    backend, settings, filters, site, pair = native_trial
    monkeypatch.setattr(causal, "MAX_DONOR_BYTES", 1)
    hooks = causal._TrialHooks(backend, site, settings, filters)
    with pytest.raises(ValueError, match="donor-memory limit"):
        hooks.run(pair[0], "donor", 17)
    assert not any(
        m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules()
    )


def test_private_causal_cli_checks_arm_context_on_replay_and_report(tmp_path, capsys):
    samples = Path(__file__).resolve().parents[1] / "examples/diffinspect/fixtures.jsonl"
    trace = tmp_path / "trace.json"
    comp = tmp_path / "comparison.json"
    path = tmp_path / "intervention" / "causal.json"
    assert main(["trace", "--model", "fixture:shapes", "--prompts", str(samples),
                 "--out", str(tmp_path), "--steps", "4", "--threads", "1"]) == 0
    assert main(["compare", "--trace", str(trace), "--out", str(comp)]) == 0
    inputs = ["--trace", str(trace), "--comparison", str(comp)]
    replay = ["trace-causal", *inputs, "--top-k", "1", "--max-pairs", "1", "--random-controls", "1",
              "--replay-prompts", str(samples), "--out", str(path.parent)]
    report = ["report", *inputs, "--causal", str(path), "--out", str(tmp_path / "report")]
    assert main(replay) == 0
    data = read_json(trace)
    rows = {row["case_id"]: row for row in data["runs"]}
    trial, = read_json(path)["trials"]
    reviews = []
    for name, arm in trial["arms"].items():
        case = rows[trial["donor_case" if name == "donor" else "receiver_case"]]
        assert case["prompt"] == "sha256:" + case["prompt_sha256"]
        reviews.append(dict(trial_id=trial["trial_id"], arm=name, review={
            "schema_version": 2, "source_kind": "human", "source": "test reviewer",
            "outcomes": ["unknown"], "image_sha256": arm["image"]["sha256"],
            "seed": case["seed"], "prompt_sha256": case["prompt_sha256"],
            "checkpoint": data["model"]["checkpoint"], "revision": data["model"]["revision"],
        }))
    overlay = tmp_path / "reviews.jsonl"
    overlay.write_text("".join(json.dumps(r) + "\n" for r in reviews), encoding="utf-8")
    assert main([*replay, "--reviews", str(overlay)]) == 0
    original = path.read_bytes()
    assert main(report) == 0

    def rejected_on_replay_and_report(original_review, field, wrong_value):
        edited = {**original_review, "review": {**original_review["review"], field: wrong_value}}
        overlay.write_text(json.dumps(edited), encoding="utf-8")
        assert main([*replay, "--reviews", str(overlay)]) == 2
        assert path.read_bytes() == original
        changed = json.loads(original)
        changed["trials"][0]["arms"][edited["arm"]]["review"][field] = wrong_value
        path.write_text(json.dumps(changed), encoding="utf-8")
        assert main(report) == 2
        path.write_bytes(original)
        assert field in capsys.readouterr().err

    by_arm = {r["arm"]: r for r in reviews}
    for name in ("donor", "identity", "transfer", "random-0"):
        other_seed = trial["receiver_seed" if name == "donor" else "donor_seed"]
        rejected_on_replay_and_report(by_arm[name], "seed", other_seed)
    for field, wrong in (("prompt_sha256", "f" * 64), ("revision", "stale"),
                         ("checkpoint", "another-checkpoint")):
        rejected_on_replay_and_report(by_arm["transfer"], field, wrong)
