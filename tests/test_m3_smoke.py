"""GPU-free config and import tests for examples/m3_smoke."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from diffusers import UNet2DConditionModel

ROOT = Path(__file__).resolve().parents[1]
SMOKE_DIR = ROOT / "examples/m3_smoke"


def _load_module():
    spec = importlib.util.spec_from_file_location("m3_smoke_script", SMOKE_DIR / "run_smoke.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _unet_groups():
    cfg = json.loads((ROOT / "benchmarks/accuracy/sd14_unet_config.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        model = UNet2DConditionModel.from_config(cfg)
    names = [name for name, _ in model.named_modules()]
    attn2 = sorted({name[:name.index("attn2") + 5] for name in names if "attn2" in name})
    return set(attn2)


def test_smoke_import_and_config_without_gpu():
    module = _load_module()
    config = json.loads((SMOKE_DIR / "config.json").read_text(encoding="utf-8"))
    for part in ("base", "tuned", "judge"):
        assert len(config[part]["revision"]) == 40
    assert config["seed"] not in (731992, 915733)
    expected_sites = [
        "down_blocks.1.attentions.0.transformer_blocks.0.attn2",
        "mid_block.attentions.0.transformer_blocks.0.attn2",
        "up_blocks.1.attentions.1.transformer_blocks.0.attn2",
        "up_blocks.2.attentions.1.transformer_blocks.0.attn2",
    ]
    assert config["sites"] == expected_sites
    assert set(config["sites"]) <= _unet_groups()
    assert len(config["attn2_all"]) == 16
    assert set(config["attn2_all"]) == _unet_groups()
    assert config["arms"] == ["full_esdx_church", "meaningful_null", "sd14_vs_sd14"]

    cases = module.build_cases(config)
    assert len(cases) == 20
    targets = [c for c in cases if c["role"] == "target"]
    matched = [c for c in cases if c["role"] == "matched"]
    assert len(targets) == 10 and len(matched) == 10
    assert all("church" in c["prompt"] and c["prompt"].startswith("a photo of a church,") for c in targets)
    assert all("house" in c["prompt"] and c["prompt"].startswith("a photo of a house,") for c in matched)
    assert len({c["seed"] for c in targets}) == 10
    for t, m in zip(targets, matched):
        assert t["seed"] == m["seed"]


def test_smoke_norm_rule_and_contact_sheet(tmp_path):
    module = _load_module()
    key = "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q.weight"
    other = "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight"
    base = {key: torch.full((8, 8), 2.0), other: torch.full((4, 4), 3.0)}
    r = 0.05
    state = module.norm_noise_state(base, ["down_blocks.0.attentions.0.transformer_blocks.0.attn2"], r, 424242)
    base_norm = float(torch.linalg.vector_norm(base[key]))
    noise_norm = float(torch.linalg.vector_norm(state[key] - base[key]))
    assert noise_norm == pytest.approx(r * base_norm, rel=1e-5)
    assert torch.equal(state[other], base[other])

    base_p, tuned_p = tmp_path / "b.png", tmp_path / "t.png"
    Image.new("RGB", (32, 32), "red").save(base_p)
    Image.new("RGB", (32, 32), "blue").save(tuned_p)
    sheet = tmp_path / "sheet.png"
    module.make_contact_sheet([base_p], [tuned_p], ["test"], sheet)
    assert Image.open(sheet).size == (408, 250)


def test_smoke_notebook_is_valid():
    nb = json.loads((SMOKE_DIR / "m3_smoke.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert any(c["cell_type"] == "code" and any("run_smoke.py" in line for line in c["source"])
               for c in nb["cells"])


def test_m3a_doc_image_total_and_calibration_order():
    text = (ROOT / "docs/m3a.md").read_text(encoding="utf-8")
    assert "**40,740**" in text and "40,980" not in text
    assert "Judge calibration precedes pilot acceptance" in text
