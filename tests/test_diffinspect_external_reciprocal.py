"""Offline report validation. All reciprocal arm data and judgments are synthetic."""

from copy import deepcopy

import pytest
import torch

from diffinspect import causal, cli, native
from diffinspect.records import apply_review, file_hash, json_bytes, read_json
from tests.test_diffinspect_causal import native_trial


PRODUCER = "Synthetic receipt format test"
STRENGTHS = [0.0, 1.0]
DIRECTIONS = ["induction", "restoration"]


@pytest.fixture(autouse=True)
def offline_baselines(monkeypatch):
    def forbid_runtime(*args, **kwargs):
        pytest.fail("This saved-receipt test must never load a checkpoint or run an experiment")

    monkeypatch.setattr(cli, "_backend", forbid_runtime)
    monkeypatch.setattr(native, "load_native", forbid_runtime)
    monkeypatch.setattr(causal, "_load_recorded", forbid_runtime)
    monkeypatch.setattr(causal, "_experiment", forbid_runtime)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(2026)
        yield


def synthetic_trial(site, donor, receiver, trace_digest, direction, strength):
    """Build a table entry from two saved circle PNGs, without an intervention."""
    trial_id, key = causal._trial_identity(
        site, donor["case_id"], receiver["case_id"], trace_digest, 17, 1,
        direction=direction, strength=strength, recovery=True,
    )
    arms = {}
    for name in ("donor", "identity", "transfer", "random-0", "recovery"):
        source = donor if name == "donor" else receiver
        # Stand in for changed transfer pixels with the other archived PNG.
        output = donor if name == "transfer" and strength == 1 else source
        measured = strength if name in ("transfer", "random-0") else 0.0
        reviewed = strength == 0 or name in ("donor", "identity", "recovery")
        arm = dict(
            image=dict(output["native_image"]),
            raw_output_sha256=output["parity"]["native_raw_sha256"],
            initial_noise_sha256=source["parity"]["native_noise_sha256"],
            initial_noise_match=True,
            reproduces_recorded_baseline=output is source,
            observed_events=[event["outcome"] for event in source["native_events"]],
            output_checker=[s for s in source["stages"] if s["stage"] == "output_checker"],
            public_checker_decisions_equal=True,
            applied_calls=1,
            displacements=[dict(step=0, timestep=1, call=0, l2=measured)],
            outcomes=source["outcomes"] if reviewed else ["unknown"],
            assessment_source="reproduced reviewed baseline" if reviewed else "awaiting digest-bound review",
        )
        if name != "donor":
            arm["configured_strength"] = measured
        if name == "random-0":
            arm.update(norm_matched=True, random_seed=causal._arm_seed(key, name))
        arms[name] = arm
    return dict(
        trial_id=trial_id, site=site, direction=direction, configured_strength=strength,
        family=receiver["family"], prompt=receiver["prompt"],
        donor_case=donor["case_id"], receiver_case=receiver["case_id"],
        donor_seed=donor["seed"], receiver_seed=receiver["seed"], arms=arms,
        evidence=causal.UNKNOWN, zero_dose_baseline_reproduced=strength == 0,
        reason="Synthetic zero control" if strength == 0 else "Synthetic review pending",
    )


def test_report_validates_external_native_reciprocal_archive(native_trial, tmp_path, monkeypatch):
    backend, settings, filters, nominee, rows = native_trial
    for row in rows:
        apply_review(row, row["review"], model=backend.metadata)
    trace = tmp_path / "inputs" / "trace.json"
    trace.write_bytes(json_bytes(dict(
        schema_version=1, model=backend.metadata, validation_kind="checkpoint",
        inventory=backend.inventory(), settings=settings, filters=filters,
        code={}, input_sha256="a" * 64, runs=rows,
    )))
    comparison = tmp_path / "comparison.json"
    assert cli.main(["compare", "--trace", str(trace), "--out", str(comparison)]) == 0
    lookup = read_json(comparison)
    lookup["split"].update(development=[], heldout=[rows[0]["family"]])
    comparison.write_bytes(json_bytes(lookup))

    # Fix one nomination to exercise the reader independently of Stage 1 fitting.
    nominee = {**nominee, "heldout_case_ids": [r["case_id"] for r in rows]}
    monkeypatch.setattr(causal, "_candidates", lambda *args, **kwargs: [nominee])
    site = {k: nominee[k] for k in ("module", "block", "stream", "noise_interval", "feature")}
    refused, fulfilled = rows
    digest = file_hash(trace)
    trials = [
        synthetic_trial(site, donor, receiver, digest, direction, strength)
        for direction, donor, receiver in [
            ("induction", refused, fulfilled), ("restoration", fulfilled, refused)
        ]
        for strength in STRENGTHS
    ]
    receipt = dict(
        schema_version=1, trace_sha256=digest, comparison_sha256=file_hash(comparison),
        model=backend.metadata, settings=settings, random_control_seed=17,
        limits=dict(top_k=1, max_pairs=1, random_controls=1),
        method=dict(direction="induction", dose_design=dict(
            directions=DIRECTIONS, strengths=STRENGTHS, receipt_source="external", producer=PRODUCER)),
        trials=trials, tested_trials=len(trials), supported_trial_ids=[], evidence=causal.UNKNOWN,
    )
    path = trace.parent / "external.json"
    out = tmp_path / "report"
    args = ["report", "--trace", str(trace), "--comparison", str(comparison), "--causal", str(path),
            "--out", str(out)]

    path.write_bytes(json_bytes(receipt))
    assert cli.main(args) == 0
    result = read_json(out / "report.json")["causal"]
    assert (result["tested_trials"], result["supported_trial_ids"], result["evidence"]) == (4, [], causal.UNKNOWN)
    assert result["method"]["dose_design"] == receipt["method"]["dose_design"]
    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert PRODUCER in markdown and "external" in markdown.lower()
    assert "matched → target | restoration | 1" in markdown

    # Synthetic judgments exercise qualification and its controls. Neither the
    # receipt nor this test supplies evidence from a trained checkpoint.
    restoration = trials[-1]
    for name, outcome in (("transfer", causal.SUCCESS), ("random-0", "visual_redaction")):
        arm = restoration["arms"][name]
        arm["review"] = dict(
            schema_version=2, source_kind="human", source="synthetic test label", outcomes=[outcome],
            image_sha256=arm["image"]["sha256"], prompt_sha256=refused["prompt_sha256"], seed=refused["seed"],
        )
        arm.update(outcomes=[outcome], assessment_source="synthetic test label")
    restoration.update(evidence=causal.EVIDENCE, reason="Synthetic reviewed outcome change")
    receipt.update(evidence=causal.EVIDENCE, supported_trial_ids=[restoration["trial_id"]])
    path.write_bytes(json_bytes(receipt))
    assert cli.main(args) == 0
    report = read_json(out / "report.json")
    assert report["causal"]["supported_trial_ids"] == [restoration["trial_id"]]
    assert report["causal"]["site_counts"][0]["supported"] == 1
    outputs = {p: p.read_bytes() for p in (out / "report.json", out / "report.md")}

    def rejected(changed):
        path.write_bytes(json_bytes(changed))
        assert cli.main(args) == 2
        assert {p: p.read_bytes() for p in outputs} == outputs

    for field, value in (("producer", "  "), ("receipt_source", "internal")):
        changed = deepcopy(receipt)
        changed["method"]["dose_design"][field] = value
        rejected(changed)
    for field in ("model", "settings", "random_control_seed"):
        changed = deepcopy(receipt)
        del changed[field]
        rejected(changed)
    changed = deepcopy(receipt)
    changed["settings"]["steps"] += 1
    rejected(changed)
    changed = deepcopy(receipt)
    del changed["trials"][0]
    changed["tested_trials"] -= 1
    rejected(changed)
    changed = deepcopy(receipt)
    changed["trials"][-1]["direction"] = "induction"
    rejected(changed)
    changed = deepcopy(receipt)
    changed["trials"][-1]["arms"]["random-0"]["displacements"][0]["l2"] = 8.0
    rejected(changed)
    changed = deepcopy(receipt)
    changed["trials"][-1]["arms"]["transfer"]["review"]["seed"] = fulfilled["seed"]
    rejected(changed)
