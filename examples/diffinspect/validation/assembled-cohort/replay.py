"""Verify strict comparison of two independent capture batches on the programmed shapes model."""

import argparse
import hashlib
import json
from pathlib import Path

from diffinspect.cli import main


FIXTURE = Path(__file__).resolve().parents[2] / "fixtures.jsonl"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args):
    if main(list(map(str, args))) != 0:
        raise RuntimeError(f"diffinspect {args[0]} failed")


def replay(out):
    out.mkdir(parents=True, exist_ok=False)
    lines = FIXTURE.read_bytes().splitlines(keepends=True)
    families = sorted({json.loads(line)["family"] for line in lines})
    # Use family names alone. Reserve two families before collecting any output.
    split = {"discovery": [], "heldout": [], "confirmation": []}
    for prefix in ("control-", "shape-"):
        group = [name for name in families if name.startswith(prefix)]
        split["confirmation"].append(group[0])
        split["discovery"].extend(group[1::2])
        split["heldout"].extend(group[2::2])
    assignment = out / "family-split.json"
    assignment.write_bytes((json.dumps(split, indent=2) + "\n").encode())
    sources = []
    for index in range(2):
        manifest = out / f"cases-{index}.jsonl"
        manifest.write_bytes(b"".join(lines[index::2]))
        folder = out / f"capture-{index}"
        run("trace", "--model", "fixture:shapes", "--prompts", manifest,
            "--steps", 4, "--threads", 1, "--out", folder)
        sources.append(folder / "trace.json")

    cohort = out / "cohort"
    run("assemble", "--trace", sources[0], "--shard", sources[1], "--out", cohort)
    trace = cohort / "trace.json"
    # Removing the two source directories from their recorded locations tests portability.
    for path in sources:
        path.parent.rename(path.parent.with_name(path.parent.name + "-original"))
    comparison = out / "comparison.json"
    run("compare", "--trace", trace, "--family-split", assignment, "--out", comparison)
    inputs = ["--trace", trace, "--comparison", comparison]
    run("trace-causal", *inputs, "--replay-prompts", FIXTURE, "--top-k", 3,
        "--max-pairs", 1, "--random-controls", 3, "--out", out / "controls")
    causal = out / "controls/causal.json"
    run("report", *inputs, "--causal", causal, "--out", out / "report")
    report_path = out / "report/report.json"
    report = json.loads(report_path.read_bytes())
    recorded = json.loads(trace.read_bytes())
    controls = report["layer_findings"]["controlled_test"]
    supported = controls["supported_trials"]
    planted = recorded["model"]["planted_region"]
    coordinates = ("module", "block", "stream", "noise_interval")
    associations = report["layer_findings"]["ranked_associations"]
    planted_direction = next(item for item in associations if item["feature"] == "directional"
                             and all(item[key] == planted[key] for key in coordinates))
    assert report["counts"]["cases"] == len(lines)
    assert all(row["parity"]["passed"] for row in recorded["runs"])
    assert report["split"]["family_split_sha256"] == digest(assignment)
    assert set(report["split"]["confirmation"]) == set(split["confirmation"])
    assert report["artifacts"]["trace"]["sha256"] == digest(trace)
    assert report["artifacts"]["comparison"]["sha256"] == digest(comparison)
    assert report["artifacts"]["causal"]["sha256"] == digest(causal)
    assert any(all(trial["site"][key] == planted[key] for key in coordinates)
               and trial["matched_random_controls"] == 3 for trial in supported)
    assert all(trial["family"] in split["confirmation"] for trial in supported)
    receipt = {
        "validation_kind": report["validation_kind"],
        "model": recorded["model"]["checkpoint"], "revision": recorded["model"]["revision"],
        "inspector_source_tree_sha256": recorded["code"]["source_tree_sha256"],
        "fixture_manifest_sha256": digest(FIXTURE), "family_split_sha256": digest(assignment),
        "capture_shards": len(recorded["cohort_assembly"]["sources"]),
        "cases": len(lines), "parity_passed": sum(r["parity"]["passed"] for r in recorded["runs"]),
        "partition_family_counts": {k: len(v) for k, v in split.items()},
        "confirmation_families": split["confirmation"], "cohort_sha256": recorded["cohort_assembly"]["cohort_sha256"],
        "trace_sha256": digest(trace), "comparison_sha256": digest(comparison),
        "causal_sha256": digest(causal), "report_sha256": digest(report_path),
        "planted_association": planted_direction, "controlled_test": controls,
    }
    (out / "receipt.json").write_bytes((json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New output directory")
    replay(parser.parse_args().out)
