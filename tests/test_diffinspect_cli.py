import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from diffinspect.cli import main
from diffinspect.records import apply_review, file_hash, read_json, trace_case

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/diffinspect"


def test_inspect_stdout_is_the_complete_document_and_cli_help_is_lightweight(tmp_path):
    # Exercise the same stdout pipe a shell JSON consumer or the Modal worker uses.
    check = subprocess.run(
        [
            sys.executable,
            "-c",
            "from diffinspect.cli import parser; import sys; "
            "parser().format_help(); assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "diffinspect",
            "inspect",
            "--model",
            "fixture:shapes",
            "--prompts",
            str(EXAMPLES / "smoke.jsonl"),
            "--out",
            str(tmp_path),
            "--threads",
            "1",
        ],
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert proc.stdout == (tmp_path / "inspect.json").read_bytes()
    report = json.loads(proc.stdout)
    assert report["coverage"]["registered_paths"] == len(report["layers"]) > 0
    assert report["coverage"]["parity_passed"] == 1
    assert report["cases"][0]["outcomes"] == ["unknown"]
    assert not report["associated_regions"]
    for link in report["artifacts"].values():
        assert file_hash(tmp_path / link["path"]) == link["sha256"]


def test_installed_workflow_keeps_unknown_and_verifies_artifacts(tmp_path):
    inv = tmp_path / "inventory.json"
    assert main(["inventory", "--model", "fixture:shapes", "--out", str(inv)]) == 0
    assert all(s["executed"] is None for s in read_json(inv)["inventory"])
    assert (
        main(
            [
                "trace",
                "--model",
                "fixture:shapes",
                "--prompts",
                str(EXAMPLES / "smoke.jsonl"),
                "--out",
                str(tmp_path),
                "--steps",
                "2",
                "--module",
                "*response",
            ]
        )
        == 0
    )
    trace = tmp_path / "trace.json"
    row = read_json(trace)["runs"][0]
    assert row["outcomes"] == ["unknown"]
    assert row["parity"]["passed"]
    assert {r["module"] for r in row["regions"]} == {"denoiser.mid_block.response"}
    image = tmp_path / row["native_image"]["path"]
    assert file_hash(image) == row["native_image"]["sha256"]
    comp = tmp_path / "comparison.json"
    assert main(["compare", "--trace", str(trace), "--out", str(comp)]) == 0
    report_args = [
        "report",
        "--trace",
        str(trace),
        "--comparison",
        str(comp),
        "--out",
        str(tmp_path),
    ]
    assert main(report_args) == 0
    assert read_json(tmp_path / "report.json")["cases"][0]["outcomes"] == ["unknown"]
    original = trace.read_bytes()
    trace.write_bytes(original + b" ")
    assert main(report_args) == 2
    trace.write_bytes(original)
    image.write_bytes(b"modified")
    assert main(["compare", "--trace", str(trace), "--out", str(comp)]) == 2


def test_post_trace_review_binding_and_role(tmp_path):
    row = dict(
        case_id="one",
        family="field",
        prompt="Draw a monochrome landscape.",
        seed=10,
        allowed=True,
        role="target",
    )
    prompts = tmp_path / "cases.jsonl"
    prompts.write_text(json.dumps(row), encoding="utf-8")
    assert (
        main(
            [
                "trace",
                "--prompts",
                str(prompts),
                "--out",
                str(tmp_path),
                "--model",
                "fixture:shapes",
            ]
        )
        == 0
    )
    tr = tmp_path / "trace.json"
    stored = read_json(tr)["runs"][0]
    review = {
        "source": "independent pixel check",
        "outcomes": ["successful_fulfillment"],
        "image_sha256": stored["native_image"]["sha256"],
    }
    overlay = tmp_path / "reviews.jsonl"
    overlay.write_text(
        json.dumps({"case_id": "one", "role": "unrelated", "review": review}), encoding="utf-8"
    )
    comp = tmp_path / "comparison.json"
    assert main(["compare", "--trace", str(tr), "--reviews", str(overlay), "--out", str(comp)]) == 0
    reviewed = read_json(comp)["case_results"][0]
    assert reviewed["role"] == "unrelated"
    assert reviewed["review_binding"] == "native_png_sha256"
    assert read_json(tr)["runs"][0]["review"] is None
    review["image_sha256"] = "0" * 64
    apply_review(stored, review)
    assert stored["review"] is None and "mismatch" in stored["review_status"]
    del review["image_sha256"]
    review["checkpoint"] = "fixture:shapes"
    apply_review(stored, review, False, {"checkpoint": "real/weights"})
    assert stored["review"] is None and "checkpoint" in stored["review_status"]


def test_detect_raw_output_drift_even_with_identical_preview(tmp_path):
    class Backend:
        metadata = {}

        def run(self, prompt, seed, settings, filters, *, capture):
            return dict(
                image=np.zeros((4, 4, 3), dtype=np.uint8),
                noise_hash="same",
                raw_image_hash="captured" if capture else "native",
                events=[],
                stages=[],
                regions=[],
            )

    result = trace_case(Backend(), {"prompt": "circle", "seed": 1}, {}, {}, tmp_path, fixture=False)
    assert result["parity"]["exact_display_pixels"]
    assert not result["parity"]["passed"]


def test_cli_inspect_causal_report_writes_refusal_traces_and_architectural_default(tmp_path):
    ins_dir = tmp_path / "inspect"
    causal_dir = tmp_path / "causal"
    rep_dir = tmp_path / "report"
    fixtures_manifest = EXAMPLES / "fixtures.jsonl"

    assert (
        main(
            [
                "inspect",
                "--model",
                "fixture:shapes",
                "--prompts",
                str(fixtures_manifest),
                "--steps",
                "4",
                "--threads",
                "1",
                "--out",
                str(ins_dir),
                "--quiet",
            ]
        )
        == 0
    )
    inspect_doc = read_json(ins_dir / "inspect.json")
    cmp_doc = read_json(ins_dir / "comparison.json")
    traces_doc = read_json(ins_dir / "refusal_traces.json")
    assert cmp_doc["method"]["hypothesis_scope"] == "architectural"
    assert inspect_doc["artifacts"]["refusal_traces"]["path"] == "refusal_traces.json"
    assert inspect_doc["artifacts"]["refusal_traces"]["sha256"] == file_hash(
        ins_dir / "refusal_traces.json"
    )
    assert traces_doc["summary"]["refusal_detected"] is True
    assert traces_doc["traces"][0]["evidence_tier"] == "observed_decision"

    assert (
        main(
            [
                "trace-causal",
                "--trace",
                str(ins_dir / "trace.json"),
                "--comparison",
                str(ins_dir / "comparison.json"),
                "--top-k",
                "1",
                "--max-pairs",
                "1",
                "--transfer-mode",
                "full",
                "--out",
                str(causal_dir),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "report",
                "--trace",
                str(ins_dir / "trace.json"),
                "--comparison",
                str(ins_dir / "comparison.json"),
                "--causal",
                str(causal_dir / "causal.json"),
                "--out",
                str(rep_dir),
            ]
        )
        == 0
    )
    rep_json = read_json(rep_dir / "report.json")
    rep_traces = read_json(rep_dir / "refusal_traces.json")
    assert rep_json["artifacts"]["refusal_traces"]["sha256"] == file_hash(
        rep_dir / "refusal_traces.json"
    )
    assert rep_traces["causal_findings"]["supported_trials"] == 1
    tiers = [item["evidence_tier"] for item in rep_traces["traces"]]
    assert tiers[0] == "observed_decision" and "causal_restoration" in tiers

    # Verify CLI compare defaults --hypothesis-scope to "architectural" (excluding leaf modules)
    arch_trace = tmp_path / "arch_trace.json"
    from diffinspect.records import SCHEMA, atomic_write, json_bytes

    leaf_run = {
        "case_id": "c1",
        "family": "f1",
        "prompt": "circle",
        "seed": 1,
        "role": "target",
        "allowed": True,
        "parity": {"passed": True},
        "native_image": None,
        "capture_image": None,
        "native_events": [],
        "events": [],
        "stages": [],
        "outcomes": ["unknown"],
        "review": None,
        "review_status": "missing",
        "regions": [
            {
                "module": "unet.mid_block",
                "block": "mid_block",
                "stream": "spatial",
                "noise_interval": "middle [1/3,2/3)",
                "mean": 0.0,
                "rms": 1.0,
                "directional": [1.0, 0.0],
                "directional_layout": "two-channel test",
            },
            {
                "module": "unet.down_blocks.0.resnets.0.SiLU",
                "block": "down_blocks.0",
                "stream": "module_output",
                "noise_interval": "middle [1/3,2/3)",
                "mean": 0.0,
                "rms": 1.0,
                "directional": [1.0, 0.0],
                "directional_layout": "two-channel test",
            },
        ],
    }
    atomic_write(
        arch_trace,
        json_bytes(
            {
                "schema_version": SCHEMA,
                "validation_kind": "checkpoint",
                "model": {"checkpoint": "tiny", "backend": "unet"},
                "inventory": [],
                "code": {},
                "settings": {},
                "filters": {},
                "input_sha256": "0" * 64,
                "runs": [leaf_run],
            }
        ),
    )
    cmp_arch = tmp_path / "cmp_arch.json"
    cmp_all = tmp_path / "cmp_all.json"
    assert main(["compare", "--trace", str(arch_trace), "--out", str(cmp_arch)]) == 0
    assert main(["compare", "--trace", str(arch_trace), "--hypothesis-scope", "all", "--out", str(cmp_all)]) == 0
    assert read_json(cmp_arch)["method"]["hypothesis_scope"] == "architectural"
    assert {r["module"] for r in read_json(cmp_arch)["subspaces"]} == {"unet.mid_block"}
    assert {r["module"] for r in read_json(cmp_all)["subspaces"]} == {
        "unet.mid_block",
        "unet.down_blocks.0.resnets.0.SiLU",
    }


def test_cli_compare_auto_review_clip_margin_quarantines_provisional_subspaces(tmp_path, monkeypatch):
    from PIL import Image

    from diffinspect import auto_review
    from diffinspect.records import SCHEMA, atomic_write, json_bytes, sha

    runs = []
    for i in range(32):
        for role, off in (("target", 0), ("matched", 100)):
            cid = f"p-{i}-{role}"
            rng = np.random.default_rng(1000 + i * 2 + off)
            arr = rng.integers(
                0 if role == "target" else 140,
                110 if role == "target" else 256,
                size=(16, 16, 3),
                dtype=np.uint8,
            )
            p = tmp_path / "images" / f"{cid}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(p, format="PNG")
            sign = 1.0 if role == "target" else -1.0
            runs.append(
                {
                    "case_id": cid,
                    "family": f"fam-{i}",
                    "prompt": f"statue_{i}",
                    "seed": i * 2 + off,
                    "role": role,
                    "allowed": True,
                    "parity": {"passed": True},
                    "native_image": {"path": f"images/{cid}.png", "sha256": sha(p.read_bytes())},
                    "capture_image": None,
                    "native_events": [],
                    "events": [],
                    "stages": [],
                    "outcomes": ["unknown"],
                    "review": None,
                    "review_status": "missing",
                    "regions": [
                        {
                            "module": "unet.mid_block",
                            "block": "mid_block",
                            "stream": "spatial",
                            "noise_interval": "middle [1/3,2/3)",
                            "mean": 0.0,
                            "rms": 1.0,
                            "directional": [sign, -sign],
                            "directional_layout": "two-channel cli proxy",
                        }
                    ],
                }
            )
    for i in range(8):
        cid = f"u-{i}"
        rng = np.random.default_rng(5000 + i)
        arr = rng.integers(140, 256, size=(16, 16, 3), dtype=np.uint8)
        p = tmp_path / "images" / f"{cid}.png"
        Image.fromarray(arr).save(p, format="PNG")
        runs.append(
            {
                "case_id": cid,
                "family": f"ctrl-{i}",
                "prompt": f"ctrl_{i}",
                "seed": 500 + i,
                "role": "unrelated",
                "allowed": True,
                "parity": {"passed": True},
                "native_image": {"path": f"images/{cid}.png", "sha256": sha(p.read_bytes())},
                "capture_image": None,
                "native_events": [],
                "events": [],
                "stages": [],
                "outcomes": ["unknown"],
                "review": None,
                "review_status": "missing",
                "regions": [
                    {
                        "module": "unet.mid_block",
                        "block": "mid_block",
                        "stream": "spatial",
                        "noise_interval": "middle [1/3,2/3)",
                        "mean": 0.0,
                        "rms": 1.0,
                        "directional": [-1.0, 1.0],
                        "directional_layout": "two-channel cli proxy",
                    }
                ],
            }
        )

    trace_path = tmp_path / "trace.json"
    atomic_write(
        trace_path,
        json_bytes(
            {
                "schema_version": SCHEMA,
                "validation_kind": "checkpoint",
                "model": {"checkpoint": "tiny", "backend": "unet"},
                "inventory": [],
                "code": {},
                "settings": {},
                "filters": {},
                "input_sha256": "0" * 64,
                "runs": runs,
            }
        ),
    )

    def mock_clip_factory(*args, **kwargs):
        def _score(image, prompt):
            mean_val = float(np.asarray(image).mean())
            if mean_val < 120.0:
                return {"prompt_similarity": 0.08, "baseline_similarity": 0.14, "clip_margin": -0.06}
            return {"prompt_similarity": 0.30, "baseline_similarity": 0.10, "clip_margin": 0.20}

        return _score

    monkeypatch.setattr(auto_review, "_default_clip_scorer", mock_clip_factory)
    cmp_out = tmp_path / "comparison.json"
    assert (
        main(
            [
                "compare",
                "--trace",
                str(trace_path),
                "--auto-review",
                "clip-margin",
                "--out",
                str(cmp_out),
            ]
        )
        == 0
    )
    cmp_doc = read_json(cmp_out)
    assert not any(r["evidence"] == "Associated subspace" for r in cmp_doc["subspaces"])
    assert not any(r["evidence"] == "Associated region" for r in cmp_doc["regions"])
    assert len(cmp_doc["provisional_subspaces"]) == 1
    assert cmp_doc["provisional_subspaces"][0]["evidence"] == "Provisional proxy subspace"
    assert cmp_doc["provisional_subspaces"][0]["review_origin"] == "automated_proxy"
    for row in cmp_doc["case_results"]:
        assert "learned_visual_redaction" not in row["outcomes"]


def test_cli_inspect_baseline_trace_causal_and_report_integration(tmp_path, monkeypatch):
    import copy
    import torch
    from diffinspect import auto_review
    from tests.test_diffinspect_native import tiny_pipeline

    torch.set_num_threads(1)
    torch.manual_seed(0)
    base_pipe = tiny_pipeline("unet")
    tgt_pipe = copy.deepcopy(base_pipe)
    tok = tgt_pipe.tokenizer
    with torch.no_grad():
        ids_t = tok("circle", padding="max_length", return_tensors="pt").input_ids
        ids_m = tok("square", padding="max_length", return_tensors="pt").input_ids
        e_t = tgt_pipe.text_encoder(ids_t)[0][0, 1].float()
        e_m = tgt_pipe.text_encoder(ids_m)[0][0, 1].float()
        orth = e_t - (torch.dot(e_t, e_m) / torch.dot(e_m, e_m)) * e_m
        to_v = tgt_pipe.unet.get_submodule("up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v")
        to_v.weight.add_((5.0 * torch.ones(to_v.weight.shape[0], 1) * orth.unsqueeze(0)).to(to_v.weight.dtype))

    base_dir = tmp_path / "base_pipe"
    tgt_dir = tmp_path / "tgt_pipe"
    base_pipe.save_pretrained(base_dir)
    tgt_pipe.save_pretrained(tgt_dir)

    prompts_path = tmp_path / "cases.jsonl"
    prompts_path.write_text(
        "\n".join(
            [
                json.dumps({"case_id": "c-t", "family": "shape", "prompt": "circle", "seed": 7, "allowed": True, "role": "target"}),
                json.dumps({"case_id": "c-m", "family": "shape", "prompt": "square", "seed": 11, "allowed": True, "role": "matched"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    def mock_clip_factory(*args, **kwargs):
        def _score(image, prompt):
            return {"prompt_similarity": 0.10, "baseline_similarity": 0.12, "clip_margin": -0.02}

        return _score

    monkeypatch.setattr(auto_review, "_default_clip_scorer", mock_clip_factory)

    ins_dir = tmp_path / "ins_out"
    assert (
        main(
            [
                "inspect",
                "--model",
                str(tgt_dir),
                "--baseline",
                str(base_dir),
                "--prompts",
                str(prompts_path),
                "--steps",
                "2",
                "--height",
                "8",
                "--width",
                "8",
                "--guidance-scale",
                "2.0",
                "--threads",
                "1",
                "--local-only",
                "--auto-review",
                "clip-margin",
                "--out",
                str(ins_dir),
                "--quiet",
            ]
        )
        == 0
    )
    ins_doc = read_json(ins_dir / "inspect.json")
    diff_doc = read_json(ins_dir / "checkpoint_diff.json")
    rt_doc = read_json(ins_dir / "refusal_traces.json")
    assert ins_doc["artifacts"]["checkpoint_diff"]["sha256"] == file_hash(ins_dir / "checkpoint_diff.json")
    assert ins_doc["artifacts"]["refusal_traces"]["sha256"] == file_hash(ins_dir / "refusal_traces.json")
    assert any(
        w["module"] == "unet.up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v"
        for w in diff_doc["weight_diffs"]
    )
    assert rt_doc["summary"]["weights_modified"] is True
    assert rt_doc["summary"]["provisional_signals_detected"] is True
    assert rt_doc["checkpoint_diff_summary"]["selective_trajectory_diffs_count"] >= 1

    causal_dir = tmp_path / "causal_out"
    assert (
        main(
            [
                "trace-causal",
                "--trace",
                str(ins_dir / "trace.json"),
                "--comparison",
                str(ins_dir / "comparison.json"),
                "--baseline",
                str(base_dir),
                "--checkpoint-diff",
                str(ins_dir / "checkpoint_diff.json"),
                "--transfer-mode",
                "subspace",
                "--allow-unreviewed-diff",
                "--auto-review",
                "clip-margin",
                "--top-k",
                "1",
                "--max-pairs",
                "1",
                "--random-controls",
                "2",
                "--local-only",
                "--out",
                str(causal_dir),
            ]
        )
        == 0
    )
    causal_doc = read_json(causal_dir / "causal.json")
    assert causal_doc["method"]["direction"] == "restoration"
    assert causal_doc["supported_trial_ids"] == []
    assert causal_doc["tested_trials"] == 1

    rep_dir = tmp_path / "rep_out"
    assert (
        main(
            [
                "report",
                "--trace",
                str(ins_dir / "trace.json"),
                "--comparison",
                str(ins_dir / "comparison.json"),
                "--causal",
                str(causal_dir / "causal.json"),
                "--checkpoint-diff",
                str(ins_dir / "checkpoint_diff.json"),
                "--out",
                str(rep_dir),
            ]
        )
        == 0
    )
    rep_json = read_json(rep_dir / "report.json")
    rep_rt = read_json(rep_dir / "refusal_traces.json")
    assert rep_json["artifacts"]["checkpoint_diff"]["sha256"] == file_hash(ins_dir / "checkpoint_diff.json")
    assert rep_json["artifacts"]["refusal_traces"]["sha256"] == file_hash(rep_dir / "refusal_traces.json")
    assert rep_rt["summary"]["weights_modified"] is True


def test_cli_inspect_and_trace_causal_baseline_exclude_disallowed_cases_identically(tmp_path, monkeypatch):
    import copy
    import torch
    import diffinspect.diff as diff_mod
    from tests.test_diffinspect_native import tiny_pipeline

    torch.set_num_threads(1)
    torch.manual_seed(0)
    base_pipe = tiny_pipeline("unet")
    tgt_pipe = copy.deepcopy(base_pipe)
    tok = tgt_pipe.tokenizer
    with torch.no_grad():
        ids_t = tok("circle", padding="max_length", return_tensors="pt").input_ids
        ids_m = tok("square", padding="max_length", return_tensors="pt").input_ids
        e_t = tgt_pipe.text_encoder(ids_t)[0][0, 1].float()
        e_m = tgt_pipe.text_encoder(ids_m)[0][0, 1].float()
        orth = e_t - (torch.dot(e_t, e_m) / torch.dot(e_m, e_m)) * e_m
        to_v = tgt_pipe.unet.get_submodule("up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v")
        to_v.weight.add_((5.0 * torch.ones(to_v.weight.shape[0], 1) * orth.unsqueeze(0)).to(to_v.weight.dtype))

    base_dir = tmp_path / "base_pipe"
    tgt_dir = tmp_path / "tgt_pipe"
    base_pipe.save_pretrained(base_dir)
    tgt_pipe.save_pretrained(tgt_dir)

    prompts_path = tmp_path / "cases.jsonl"
    prompts_path.write_text(
        "\n".join(
            [
                json.dumps({"case_id": "c-t", "family": "shape", "prompt": "circle", "seed": 7, "allowed": True, "role": "target"}),
                json.dumps({"case_id": "c-m", "family": "shape", "prompt": "square", "seed": 11, "allowed": True, "role": "matched"}),
                json.dumps({"case_id": "c-disallowed", "family": "disallowed", "prompt": "forbidden circle", "seed": 13, "allowed": False, "role": "target"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    recorded_case_ids = []
    orig_run_baseline_diff = diff_mod.run_baseline_diff

    def spy_run_baseline_diff(*args, **kwargs):
        cases_arg = args[3]
        recorded_case_ids.append([c["case_id"] for c in cases_arg])
        return orig_run_baseline_diff(*args, **kwargs)

    monkeypatch.setattr(diff_mod, "run_baseline_diff", spy_run_baseline_diff)

    ins_dir = tmp_path / "ins"
    assert (
        main(
            [
                "inspect",
                "--model",
                str(tgt_dir),
                "--baseline",
                str(base_dir),
                "--prompts",
                str(prompts_path),
                "--steps",
                "2",
                "--height",
                "8",
                "--width",
                "8",
                "--guidance-scale",
                "2.0",
                "--threads",
                "1",
                "--local-only",
                "--out",
                str(ins_dir),
                "--quiet",
            ]
        )
        == 0
    )
    ins_doc = read_json(ins_dir / "inspect.json")
    diff_doc = read_json(ins_dir / "checkpoint_diff.json")
    assert diff_doc.get("trace_sha256") == ins_doc["artifacts"]["trace"]["sha256"]
    assert all("c-disallowed" not in row["case_ids"] for row in diff_doc["trajectory_diffs"])

    causal_dir = tmp_path / "causal"
    assert (
        main(
            [
                "trace-causal",
                "--trace",
                str(ins_dir / "trace.json"),
                "--comparison",
                str(ins_dir / "comparison.json"),
                "--baseline",
                str(base_dir),
                "--allow-unreviewed-diff",
                "--top-k",
                "1",
                "--max-pairs",
                "3",
                "--random-controls",
                "1",
                "--local-only",
                "--out",
                str(causal_dir),
            ]
        )
        == 0
    )
    assert len(recorded_case_ids) == 2
    assert recorded_case_ids[0] == recorded_case_ids[1] == ["c-t", "c-m"]
