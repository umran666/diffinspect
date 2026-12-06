"""Recompute the compact benchmark receipt using the public CLI and archived evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


ARCHIVES = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def cli(*args):
    subprocess.run([sys.executable, "-m", "diffinspect", *map(str, args)], check=True)


def archive(root, name):
    path = ARCHIVES / name
    with ZipFile(path) as files:
        files.extractall(root)
    return {"archive": name, "archive_sha256": digest(path), "trace_sha256": digest(root / "trace.json")}


def replay(out):
    fixture = out / "retrieval"
    source = archive(fixture, "0.5.0/fixture-replay.zip")
    cli("localize", "--trace", fixture / "trace.json", "--out", fixture / "replayed.json")
    ranking = read(fixture / "replayed.json")
    baselines = ranking["validation"]["baseline_comparison"]
    result = {"retrieval": {**source, "analysis": ranking["analysis"], "cases": len(ranking["labels"]["cases"]),
                            "split_seed": ranking["ranking"]["split"]["seed"],
                            "measured_sites": ranking["summary"]["measured_sites"],
                            "top_k": baselines["top_k"], "common_support": baselines["support"],
                            "reference_module": baselines["reference_module"],
                            "methods": {k: v["reference"] for k, v in baselines["methods"].items()}}}
    for key in ("shapes", "sd14"):
        folder = out / key
        original = archive(folder, f"two-stage/{key}.zip")
        generated = folder / "replayed"
        cli("report", "--trace", folder / "trace.json", "--comparison", folder / "comparison.json",
            "--causal", folder / "intervention/causal.json", "--out", generated)
        report = read(generated / "report.json")
        findings = report["layer_findings"]
        result[key] = {**original, "validation_kind": findings["validation_kind"],
                       "comparison_sha256": digest(folder / "comparison.json"),
                       "controlled_artifact_sha256": digest(folder / "intervention/causal.json"),
                       "cases": report["counts"]["cases"], "decisions": findings["decision_sites"],
                       "qualified_associations": len(findings["ranked_associations"]),
                       "controlled_test": findings["controlled_test"]}
    # The bound labels in this archive were assigned by a salted seed hash independent of pixels.
    controls = fixture / "controls"
    null = out / "null"
    cli("inspect", "--model", "fixture:shapes", "--prompts", controls / "cases.jsonl", "--steps", 4,
        "--threads", 1, "--detail-module", "denoiser.mid_block.response", "--detail-mode", "summary",
        "--out", null, "--quiet")
    cli("localize", "--trace", null / "trace.json", "--labels", controls / "null-labels.jsonl",
        "--out", null / "null.json")
    negative = read(null / "null.json")
    result["synthetic_null"] = {"cases": len(negative["labels"]["cases"]),
                                "manifest_sha256": digest(controls / "cases.jsonl"),
                                "labels_sha256": digest(controls / "null-labels.jsonl"),
                                "control": negative["validation"]["negative_control"]}
    output = out / "retrieval.json"
    output.write_bytes((json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
    print(output, digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Directory for extracted archives and regenerated reports")
    replay(parser.parse_args().out)
