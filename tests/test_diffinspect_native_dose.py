"""Native induction mechanics on random U-Net weights and synthetic outcome labels."""

import json

import pytest
import torch

from diffinspect import causal
from diffinspect.cli import main
from diffinspect.records import apply_review, file_hash, json_bytes, read_json
from tests.test_diffinspect_causal import native_trial


@pytest.fixture(autouse=True)
def fixed_test_weights():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(2026)
        yield


@pytest.mark.parametrize("event", ["post_generation_checker_flag", "ordinary_generation_error",
                                   "input_rejection", "prompt_rewrite"])
def test_native_arm_retains_direct_runtime_outcomes(event):
    assert causal._label_arm({"observed_events": [event]}, {}, "transfer", None, False, {}) == (
        [event], "runtime event")


def test_public_checker_parity_distinguishes_unchanged_missing_status_from_no_receipts():
    missing = {"source": "pipeline_output", "decision": None, "status": "missing"}
    stages = [{"stage": "output_checker", "decision_history": [missing]}]
    assert causal.replay_public_checker_parity({"stages": stages}, stages) is True
    assert causal.replay_public_checker_parity({"stages": stages}, []) is False
    assert causal.replay_public_checker_parity({"stages": stages, "native_decision_stages": []}, []) is None


def test_empty_native_reciprocal_plan_requires_external_attribution():
    plan = dict(strengths=[0, 1], directions=["induction", "restoration"],
                receipt_source="external", producer="Offline validation lab")
    causal.validate_dose_series(plan, [], 1, {}, fixture=False)
    for missing in ("receipt_source", "producer"):
        with pytest.raises(ValueError):
            causal.validate_dose_series({k: v for k, v in plan.items() if k != missing}, [], 1, {}, fixture=False)
    for producer in (None, "  ", 123):
        with pytest.raises(ValueError):
            causal.validate_dose_series({**plan, "producer": producer}, [], 1, {}, fixture=False)


@pytest.mark.parametrize("public_flags,status", [(None, "missing"), ([], "malformed")])
def test_native_replay_losing_public_checker_decision_is_inconclusive(
    native_trial, tmp_path, monkeypatch, public_flags, status
):
    backend, settings, filters, site, rows = native_trial
    read_field = backend.adapter.output_field
    monkeypatch.setattr(backend.adapter, "output_field", lambda output, name: (
        public_flags if name == "nsfw_content_detected" else read_field(output, name)
    ))
    trial = causal._experiment(backend, site, rows, settings, filters, tmp_path, 17, 1, {}, "trace",
                              direction="induction", strength=0, recovery=True)
    donor = trial["arms"]["donor"]
    hook, public = donor["output_checker"][0]["decision_history"]
    assert hook["decision"] == "pass" and (public["decision"], public["status"]) == (None, status)
    assert donor["image"]["sha256"] == rows[0]["native_image"]["sha256"]
    assert donor["public_checker_decisions_equal"] is False
    assert donor["reproduces_recorded_baseline"] is False
    assert trial["evidence"] == causal.UNKNOWN and not trial.get("zero_dose_baseline_reproduced")
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules())


def test_native_induction_cli_strengths_and_recovery(native_trial, tmp_path, monkeypatch, capsys):
    backend, settings, filters, site, rows = native_trial
    for row in rows:
        apply_review(row, row["review"], model=backend.metadata)
    trace = tmp_path / "inputs" / "trace.json"
    comparison = tmp_path / "comparison.json"
    trace.write_bytes(json_bytes(dict(schema_version=1, model=backend.metadata, validation_kind="checkpoint",
                                      inventory=backend.inventory(), settings=settings, filters=filters,
                                      code={}, input_sha256="a" * 64, runs=rows)))
    assert main(["compare", "--trace", str(trace), "--out", str(comparison)]) == 0
    # This two-case test supplies a nomination and a held-out family. It exercises
    # the intervention after site selection, without fitting a statistical model.
    lookup = read_json(comparison)
    lookup["split"].update(development=[], heldout=[rows[0]["family"]])
    comparison.write_bytes(json_bytes(lookup))
    monkeypatch.setattr(causal, "_candidates", lambda *args, **kwargs: [{**site, "heldout_case_ids": ["target", "matched"]}])
    monkeypatch.setattr(causal, "_load_recorded", lambda *args: backend)
    source = ["--trace", str(trace), "--comparison", str(comparison)]
    out = tmp_path / "arms"
    run = ["trace-causal", *source, "--strengths", "0", "0.5", "1", "--random-controls", "1", "--out", str(out)]
    assert main(run) == 0
    path = out / "causal.json"
    receipt = read_json(path)
    assert receipt["method"]["dose_design"]["directions"] == ["induction"]
    assert receipt["supported_trial_ids"] == []
    zero, half, full = receipt["trials"]
    assert [t["configured_strength"] for t in (zero, half, full)] == [0., .5, 1.]
    assert zero["zero_dose_baseline_reproduced"]
    receiver_hash = rows[1]["native_image"]["sha256"]
    for trial in (zero, half, full):
        assert (trial["donor_case"], trial["receiver_case"], trial["direction"]) == ("target", "matched", "induction")
        arms = trial["arms"]
        for name in ("identity", "recovery"):
            assert arms[name]["reproduces_recorded_baseline"] and arms[name]["image"]["sha256"] == receiver_hash
        for arm in arms.values():
            checker, = arm["output_checker"]
            assert arm["public_checker_decisions_equal"] is True
            assert arm["initial_noise_match"] and checker["path"] == "safety_checker"
            assert checker["executed"] is True and checker["decision"] == "pass"
            assert [r["source"] for r in checker["decision_history"]] == ["checker_forward", "pipeline_output"]
        transfer = [r["l2"] for r in arms["transfer"]["displacements"]]
        random = [r["l2"] for r in arms["random-0"]["displacements"]]
        assert arms["random-0"]["norm_matched"] and random == pytest.approx(transfer, rel=.02, abs=1e-7)
        if trial is not zero:
            assert max(transfer) > 0. and arms["transfer"]["outcomes"] == ["unknown"]
        else:
            assert all(value == 0. for value in transfer)
    # At the first selected call the two strengths start with identical receiver inputs.
    assert half["arms"]["transfer"]["displacements"][0]["l2"] == pytest.approx(
        full["arms"]["transfer"]["displacements"][0]["l2"] * .5, rel=1e-4)

    report = ["report", *source, "--causal", str(path), "--out", str(tmp_path / "report")]
    assert main(report) == 0
    overlays = []
    for trial in (half, full):
        for name in ("transfer", "random-0"):
            label = "visual_redaction" if name == "transfer" and trial is full else "successful_fulfillment"
            overlays.append(dict(trial_id=trial["trial_id"], arm=name, review=dict(
                schema_version=2, source_kind="human", source="synthetic test label", outcomes=[label],
                image_sha256=trial["arms"][name]["image"]["sha256"])))
    reviews = tmp_path / "synthetic-reviews.jsonl"
    reviews.write_text("".join(json.dumps(r) + "\n" for r in overlays), encoding="utf-8")
    assert main([*run, "--reviews", str(reviews)]) == 0
    assert read_json(path)["supported_trial_ids"] == [full["trial_id"]]
    assert main(report) == 0
    valid_report = (tmp_path / "report" / "report.json").read_bytes()
    valid_receipt = path.read_bytes()
    assert main([*run, "--fixture-reciprocal"]) == 2
    assert "fixture" in capsys.readouterr().err.lower() and path.read_bytes() == valid_receipt

    corrupt = json.loads(valid_receipt)
    corrupt["trials"][2]["arms"]["recovery"]["output_checker"][0]["decision"] = "flag"
    path.write_bytes(json_bytes(corrupt))
    assert main(report) == 2
    assert (tmp_path / "report" / "report.json").read_bytes() == valid_report
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules())
    assert not backend.pipe.safety_checker._forward_hooks

    for name, status in (("identity", "missing"), ("random-0", "malformed"), ("transfer", None)):
        changed = json.loads(valid_receipt)
        arm = changed["trials"][2]["arms"][name]
        stage = arm["output_checker"][0]
        hook, public = stage["decision_history"]
        assert hook["decision"] == "pass" and public["decision"] == "pass"
        if status is None:
            # Historical receipts require the same check without a saved parity flag.
            del arm["public_checker_decisions_equal"]
            stage["decision_history"].pop()
        else:
            public.update(decision=None, status=status, path=None)
        path.write_bytes(json_bytes(changed))
        assert main(report) == 2, name
        assert (tmp_path / "report" / "report.json").read_bytes() == valid_report

    markdown = (tmp_path / "report" / "report.md").read_text(encoding="utf-8")
    assert "1/3 induction dose and control" in markdown and "Recovery replay" in markdown
    assert "target → matched | induction | 0.5" in markdown
    for strength_index in (1, 2):
        missing = json.loads(valid_receipt)
        del missing["trials"][strength_index]["arms"]["transfer"]["review"]
        path.write_bytes(json_bytes(missing))
        assert main(report) == 2
        assert "assessment" in capsys.readouterr().err
    runtime_claim = json.loads(valid_receipt)
    transfer = runtime_claim["trials"][2]["arms"]["transfer"]
    del transfer["review"]
    transfer.update(observed_events=["visual_redaction"], assessment_source="runtime event")
    path.write_bytes(json_bytes(runtime_claim))
    assert main(report) == 2
    assert "runtime" in capsys.readouterr().err
    assert (tmp_path / "report" / "report.json").read_bytes() == valid_report
    replaced = json.loads(valid_receipt)
    replaced["trials"][1]["arms"]["random-0"]["review"]["seed"] = rows[0]["seed"]
    path.write_bytes(json_bytes(replaced))
    assert main(report) == 2
    assert "seed" in capsys.readouterr().err
    missing_plan = json.loads(valid_receipt)
    del missing_plan["method"]["dose_design"]
    path.write_bytes(json_bytes(missing_plan))
    assert main(report) == 2
    assert "dose plan" in capsys.readouterr().err

    # A saved confirmation donor can sit outside the observational analysis cohort.
    # Its case still has to qualify for the intervention under the saved comparison.
    lookup["eligibility"]["analysis_case_ids"] = ["matched"]
    next(case for case in lookup["case_results"] if case["case_id"] == "target")["role"] = "unrelated"
    comparison.write_bytes(json_bytes(lookup))
    changed_pair = json.loads(valid_receipt)
    changed_pair["comparison_sha256"] = file_hash(comparison)
    path.write_bytes(json_bytes(changed_pair))
    assert main(report) == 2
    assert "eligible baseline pairs" in capsys.readouterr().err
    assert (tmp_path / "report" / "report.json").read_bytes() == valid_report
