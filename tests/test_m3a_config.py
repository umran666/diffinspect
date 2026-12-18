"""Docs/config tests for the M3a pre-registration."""

from __future__ import annotations

import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "benchmarks/accuracy/m3a.json"


def test_m3a_seeds_are_unique_for_all_60_cases():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    prompts = config["prompts"]
    families = prompts["style_families"]
    draws = prompts["draws_per_family"]
    assert len(families) == 5 and draws == 12
    assert "1000 * family_index + 17 * draw" in prompts["seed_rule"]

    run_seed = "abcdef0123456789"
    limit = 2**63 - 1000
    seeds = [(int(run_seed, 16) + 1000 * family_index + 17 * draw) % limit
             for family_index in range(len(families))
             for draw in range(draws)]
    assert len(seeds) == 60
    assert len(set(seeds)) == 60
