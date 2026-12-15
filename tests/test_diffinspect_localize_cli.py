import json
from pathlib import Path

from diffinspect.cli import main
from diffinspect.records import file_hash


EXAMPLES = Path(__file__).resolve().parents[1] / "examples/diffinspect"


def test_inspect_and_offline_localize_reproduce_selected_steps_and_labels(tmp_path):
    source = tmp_path / "scan"
    args = ["inspect", "--model", "fixture:shapes", "--prompts", str(EXAMPLES / "fixtures.jsonl"),
            "--steps", "4", "--threads", "1", "--quiet", "--detail-module", "denoiser.mid_block.response",
            "--detail-mode", "summary", "--reliability-top-k", "8"]
    assert main([*args, "--out", str(source)]) == 0
    trace = str(source / "trace.json")
    original = source / "localization.json"
    saved = json.loads(original.read_bytes())
    inspect = json.loads((source / "inspect.json").read_bytes())
    assert saved["summary"] == inspect["localization"]
    assert inspect["layer_findings"]["controlled_test"]["status"] == "no_trial_artifact"
    tests_by_id = {m["discovery_best_site_id"]: m for m in saved["validation"]["top_modules"]}
    for module in inspect["localization"]["top_modules"]:
        tested = tests_by_id[module["best_site_id"]]
        assert module["heldout_familywise_p"] == tested["heldout_familywise_p"]
        assert module["heldout_power_floor"] == tested["heldout_power_floor"]
        assert module["validation_label"] == tested["validation_label"]
        assert module["discovery_families"] == tested["discovery_families"]
        assert module["heldout_families"] == tested["heldout_families"]
    assert "baseline_comparison" in saved["validation"]
    assert inspect["artifacts"]["localization"]["sha256"] == file_hash(original)
    assert saved["validation"]["fixture_recovery"]["status"] == "recovered"
    step = next(s for s in saved["ranking"]["sites"] if s["source"] == "timestep_regions" and s["step_index"] == 2)
    assert step["noise_level"] == .5 and step["observations"][0]["sidecar_lines"]
    assert saved["labels"]["signal_counts"]["refusal_associated"] == 42
    replay = tmp_path / "replay.json"
    assert main(["localize", "--trace", trace, "--reliability-top-k", "8", "--out", str(replay)]) == 0
    assert original.read_bytes() == replay.read_bytes()

    other = tmp_path / "full"
    assert main([*args, "--full-statistics", "--out", str(other)]) == 0
    assert main(["localize", "--trace", trace, "--replicate", str(other / "trace.json"), "--out", str(replay)]) == 0
    result = json.loads(replay.read_bytes())["validation"]["replications"][0]
    assert result["status"] == "measured" and result["changed_dimensions"] == ["capture"]
    assert result["rank_agreement"]["spearman"] > .99


def test_inputs_and_sidecar_integrity_survive_invalid_localize_outputs(tmp_path):
    assert main(["inspect", "--model", "fixture:shapes", "--prompts", str(EXAMPLES / "smoke.jsonl"),
                 "--detail-module", "denoiser.mid_block.response", "--detail-mode", "summary",
                 "--threads", "1", "--out", str(tmp_path), "--quiet"]) == 0
    trace = tmp_path / "trace.json"
    row = json.loads(trace.read_bytes())["runs"][0]
    common = ["localize", "--trace", str(trace)]
    detail = tmp_path / row["detail_capture"]["artifact"]["path"]
    for path in (trace, tmp_path / row["native_image"]["path"], detail):
        before = path.read_bytes()
        assert main([*common, "--out", str(path)]) == 2
        assert path.read_bytes() == before
    output = tmp_path / "check.json"
    assert main([*common, "--reviews", str(tmp_path / "missing.jsonl"), "--out", str(output)]) == 2
    detail.write_bytes(detail.read_bytes() + b" ")
    assert main([*common, "--out", str(output)]) == 2
    assert not output.exists()
