"""Materialize inputs and run the blind pipeline. Deliberately imports no answer module."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import fixtures, runner

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="directory for inputs and receipts")
    parser.add_argument("--scenario", choices=fixtures.SCENARIOS, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    scenarios = (args.scenario,) if args.scenario else fixtures.SCENARIOS
    seeds = (args.seed,) if args.seed else fixtures.SEEDS
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for scenario in scenarios:
        for seed in seeds:
            case = args.out / f"{scenario}-{seed}"
            spec = fixtures.plan(scenario, seed)
            inputs = fixtures.materialize(spec, case / "input")
            receipt = runner.run(case / "input", case / "receipt")
            manifest[f"{scenario}/{seed}"] = {"inputs": inputs,
                                              "overall": receipt["returned"]["overall"]}
            print(f"{scenario}/{seed}: {receipt['returned']['overall']}")
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
