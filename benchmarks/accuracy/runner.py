"""Blind pipeline runner. It never imports the answer module or reads the answer key.

Inputs are exactly three files written by ``fixtures.materialize`` (plus optional
localization inputs): a tuned weight file, a case manifest and a label configuration.
The runner executes the real CLI, applies the label gates declared by those inputs, and
writes a receipt with input digests, provenance and the commands it ran. No status is
looked up from an answer key; scoring happens later in ``score.py``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from diffinspect import claims
from diffinspect.records import provenance

MAX_SET = 4
MIN_EFFECT = 0.5
MIN_CASES = 3


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cli(args: list[str]) -> None:
    subprocess.run([sys.executable, "-m", "diffinspect", *args], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def run(input_dir: Path, output_dir: Path) -> dict:
    """Execute the real pipeline on one materialized fixture; return a blind receipt."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    labels = json.loads((input_dir / "labels.json").read_text(encoding="utf-8"))
    gate = claims.label_gate(labels)
    commands: list[list[str]] = []

    patch_dir = output_dir / "patch"
    patch_dir.mkdir(parents=True, exist_ok=True)
    patch_argv = ["weight-patch", "--base", "fixture:planted",
                  "--tuned", str((input_dir / "tuned.safetensors").resolve()),
                  "--prompts", str((input_dir / "cases.jsonl").resolve()),
                  "--granularity", "module", "--max-set", str(MAX_SET),
                  "--min-effect", str(MIN_EFFECT), "--min-cases", str(MIN_CASES),
                  "--out", str(patch_dir.resolve()), "--threads", "1"]
    _cli(patch_argv)
    commands.append(patch_argv)
    patch = json.loads((patch_dir / "weight_patch.json").read_bytes())

    underpowered = False
    localization = None
    if (input_dir / "localization_cases.jsonl").is_file():
        loc_dir = output_dir / "localization"
        loc_dir.mkdir(parents=True, exist_ok=True)
        inspect_argv = ["inspect", "--model", "fixture:shapes",
                        "--prompts", str((input_dir / "localization_cases.jsonl").resolve()),
                        "--steps", "4", "--threads", "1", "--out", str(loc_dir.resolve()), "--quiet"]
        _cli(inspect_argv)
        commands.append(inspect_argv)
        loc_argv = ["localize", "--trace", str((loc_dir / "trace.json").resolve()),
                    "--family-split", str((input_dir / "family_split.json").resolve()),
                    "--out", str((loc_dir / "localization.json").resolve())]
        _cli(loc_argv)
        commands.append(loc_argv)
        document = json.loads((loc_dir / "localization.json").read_bytes())
        candidates = document["validation"]["top_candidates"]
        underpowered = bool(candidates) and all(
            row["validation_label"] == "underpowered" for row in candidates)
        localization = {"status": document["summary"]["status"],
                        "heldout_families": [row["heldout_families"] for row in candidates],
                        "validation_labels": [row["validation_label"] for row in candidates],
                        "power_floors": [row["heldout_power_floor"] for row in candidates]}

    # The power floor gates every positive, just as the label gate does.
    power_gate = {"passed": False, "reason": "underpowered held-out design"} if underpowered else {"passed": True}
    gated = lambda status: claims.cap(status, power_gate if underpowered else gate)  # noqa: E731
    sites = [{"group": site["group"], "raw_status": site["status"],
              "status": gated(site["status"])} for site in patch["sites"]]
    distributed = patch.get("distributed")
    distributed_status = gated(distributed["status"]) if distributed else None

    raw_overall = patch["overall"]["status"]
    if distributed_status in (claims.DISTRIBUTED, claims.LOCATED):
        final_overall = distributed_status
    else:
        positives = [site["status"] for site in sites]
        final_overall = next((status for status in claims._STRENGTH if status in positives), claims.NOT_FOUND)
        # Preserve the tool's own overall reason for null/decoy and partial-direction runs.
        if raw_overall == claims.NOT_FOUND:
            final_overall = claims.NOT_FOUND

    receipt = {
        "schema_version": 1,
        "kind": "blind_run",
        "inputs": {name: _sha(input_dir / name) for name in sorted(p.name for p in input_dir.iterdir() if p.is_file())},
        "provenance": provenance(),
        "commands": [" ".join(command) for command in commands],
        "label_gate": gate,
        "localization": localization,
        "raw": {"overall": raw_overall,
                "sites": {site["group"]: site["status"] for site in patch["sites"]},
                "distributed": (distributed or {}).get("set", []),
                "distributed_status": (distributed or {}).get("status"),
                "informative_cases": len(patch["informative_cases"])},
        "returned": {"overall": final_overall,
                     "sites": {site["group"]: site["status"] for site in sites},
                     "distributed": (distributed or {}).get("set", []),
                     "distributed_status": distributed_status},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
    return receipt
