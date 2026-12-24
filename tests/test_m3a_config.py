"""Docs/config tests for the M3a pre-registration."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from diffusers import UNet2DConditionModel

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "benchmarks/accuracy/m3a.json"
UNET_CONFIG = ROOT / "benchmarks/accuracy/sd14_unet_config.json"


def _config_groups():
    cfg = json.loads(UNET_CONFIG.read_text(encoding="utf-8"))
    with torch.device("meta"):
        model = UNet2DConditionModel.from_config(cfg)
    names = [name for name, _ in model.named_modules()]
    attn2 = sorted({name[:name.index("attn2") + 5] for name in names if "attn2" in name})
    attn1 = sorted({name[:name.index("attn1") + 5] for name in names if "attn1" in name})
    resnets = sorted({name[:name.index("resnets") + 9] for name in names if ".resnets." in name})
    return attn2, attn1, resnets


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


def test_m3a_scanned_sites_and_decoy_selection():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    attn2, attn1, resnets = _config_groups()
    assert len(attn2) == 16

    # Church only; airliner deferred replication.
    assert [pair["id"] for pair in config["pairs"]] == ["esdx-church"]
    assert [pair["id"] for pair in config["deferred_replication"]] == ["esdx-airliner"]

    choice = config["decoy_choice"]
    rng = random.Random(choice["seed"])
    assert sorted(rng.sample(attn1, 8)) == choice["attn1_modules"]
    assert sorted(rng.sample(resnets, 8)) == choice["resnet_modules"]
    assert set(choice["attn1_modules"]).isdisjoint(attn2)
    assert set(choice["resnet_modules"]).isdisjoint(attn2)

    arms = {arm["id"]: arm for arm in config["known_answer_arms"]["arms"]}
    assert arms["subset-transplant"]["scanned_sites"] == attn2
    assert arms["decoy"]["scanned_sites"] == attn2 + choice["attn1_modules"] + choice["resnet_modules"]
    assert arms["meaningful-null"]["scanned_sites"] == attn2
    assert config["pairs"][0]["scanned_sites"] == attn2

    valid_groups = set(attn2) | set(attn1) | set(resnets)
    for arm in arms.values():
        perturbed = set(arm["perturbed_modules"])
        scanned = set(arm["scanned_sites"])
        assert perturbed <= scanned
        assert perturbed <= valid_groups
        assert scanned <= valid_groups

    # Descriptive scanned sites are also valid SD1.4 UNet modules.
    assert set(config["pairs"][0]["scanned_sites"]) <= valid_groups

    # Fixed literal pilot seed is distinct from run_seed.
    run_seed = int("abcdef0123456789", 16)
    assert isinstance(config["pilot_seed"], int)
    assert config["pilot_seed"] != run_seed
