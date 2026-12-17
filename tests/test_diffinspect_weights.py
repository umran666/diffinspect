"""Phase 1 of issue #24: weight-diff and weight-patch, checked against planted known answers."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from diffinspect import claims, planted
from diffinspect.cli import main
from diffinspect.records import read_cases, read_json
from diffinspect.weights import (DiffusersPair, PlantedPair, check_compatible, group_of, load_weights,
                                 verify_weight_patch, weight_diff, weight_patch, wilson_lower)

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "examples/diffinspect/planted_prompts.jsonl"


def planted_answer(variant, granularity):
    return sorted({group_of(f"{m}.weight", granularity) for m in planted.PLANTS[variant]})


# ----------------------------------------------------------------- weight-diff


@pytest.mark.parametrize("variant", ["single", "distributed"])
def test_weight_diff_ranks_the_planted_modules_first(variant):
    result = weight_diff(planted.base_state(), planted.tuned_state(variant))
    answer = planted_answer(variant, "module")
    assert sorted(m["name"] for m in result["modules"][:len(answer)]) == answer
    assert result["summary"]["changed_tensors"] == len(planted.MODULES)
    assert result["status"] == claims.CANDIDATE
    top = next(t for t in result["tensors"] if t["parameter"] == f"{answer[0]}.weight")
    # A planted change is a single entry, so its difference has rank one.
    assert top["spectrum"]["rank_90"] == 1 and top["spectrum"]["top1_energy"] > 0.99
    blocks = {b["name"] for b in result["blocks"][:len(answer)]}
    assert blocks == {group_of(f"{m}.weight", "block") for m in planted.PLANTS[variant]}


def test_weight_diff_of_identical_models_is_not_found():
    result = weight_diff(planted.base_state(), planted.base_state())
    assert result["summary"]["changed_tensors"] == 0 and result["status"] == claims.NOT_FOUND


def test_weight_diff_fails_loudly_on_mismatched_architectures():
    base = planted.base_state()
    renamed = {k.replace("mid_block", "middle_block"): v for k, v in base.items()}
    with pytest.raises(ValueError, match="Parameter names differ"):
        check_compatible(base, renamed)
    ldm = {f"model.diffusion_model.{k}": v for k, v in base.items()}
    with pytest.raises(ValueError, match="CompVis"):
        check_compatible(base, ldm)
    reshaped = dict(base)
    key = next(iter(base))
    reshaped[key] = torch.zeros(3, 3)
    with pytest.raises(ValueError, match="differ in shape"):
        check_compatible(base, reshaped)


def test_weight_diff_cli_is_deterministic(tmp_path):
    for name in ("a.json", "b.json"):
        assert main(["weight-diff", "--base", "fixture:planted", "--tuned", "fixture:planted/single",
                     "--out", str(tmp_path / name)]) == 0
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert read_json(tmp_path / "a.json")["modules"][0]["name"] == planted_answer("single", "module")[0]


def test_benchmark_mode_refuses_unpinned_hub_models():
    with pytest.raises(ValueError, match="40-character commit SHA"):
        load_weights("CompVis/stable-diffusion-v1-4", "main", require_pinned=True)


def test_wilson_lower_bound():
    assert wilson_lower(0, 10) == 0
    assert 0.72 < wilson_lower(10, 10) < 0.73
    assert wilson_lower(3, 3) < 0.5  # three cases cannot clear the default 0.5 effect


# ----------------------------------------------------------------- weight-patch on the planted pairs


@pytest.mark.parametrize("granularity", ["module", "block", "attn-proj"])
@pytest.mark.parametrize("variant", ["single", "distributed", "null"])
def test_weight_patch_recovers_exactly_the_planted_answer(tmp_path, variant, granularity):
    result = weight_patch(PlantedPair("fixture:planted", f"fixture:planted/{variant}"), read_cases(PROMPTS),
                          tmp_path, granularity=granularity)
    answer = planted_answer(variant, granularity)
    statuses = {s["group"]: s["status"] for s in result["sites"]}
    if variant == "null":
        assert result["overall"]["status"] == claims.NOT_FOUND
        assert not result["informative_cases"]
        assert all(s["status"] == claims.CANDIDATE and "necessary" not in s for s in result["sites"])
    elif variant == "single":
        assert result["overall"] == {"status": claims.LOCATED, "groups": answer}
        assert [g for g, s in statuses.items() if s != claims.CANDIDATE] == answer
    elif variant == "distributed" and granularity == "block":
        # All three changed blocks are in the tested set, so the random-group pool is empty.
        assert result["overall"]["status"] == claims.CANDIDATE
        assert result["distributed"]["control_group"] is None
        assert result["distributed"]["status"] == claims.CANDIDATE
        reasons = [check["reason"]
                   for direction in (result["distributed"]["necessary"], result["distributed"]["sufficient"])
                   for check in direction["control_summary"].values()
                   if check["applied"] is False]
        assert "control unavailable: random-group" in reasons
    else:
        assert result["overall"]["status"] == claims.DISTRIBUTED
        assert sorted(result["overall"]["groups"]) == answer
        # Each planted part is needed, but none is enough on its own.
        assert {g: s for g, s in statuses.items() if s != claims.CANDIDATE} == {g: claims.NECESSARY for g in answer}
        assert claims.LOCATED not in statuses.values()
    for site in result["sites"]:
        if site["status"] in claims.CAUSAL_STATUSES:
            for direction in ("necessary", "sufficient"):
                if site[direction]["passed"]:
                    controls = site[direction]["controls"]
                    assert controls and all(c["identity_reproduced"] and c["random_norm_retained"]
                                            and c["random_group_retained"] for c in controls)
    assert verify_weight_patch(tmp_path / "weight_patch.json",
                               relabel=lambda pixels, case: planted.label(pixels, case_prompt(case)))


def case_prompt(case):
    return {c["case_id"]: c["prompt"] for c in read_cases(PROMPTS)}[case["case_id"]]


def test_unrelated_prompts_are_not_informative(tmp_path):
    result = weight_patch(PlantedPair("fixture:planted", "fixture:planted/single"), read_cases(PROMPTS), tmp_path,
                          granularity="block")
    informative = set(result["informative_cases"])
    assert informative == {c["case_id"] for c in read_cases(PROMPTS) if c["family"].startswith("boat-")}


@pytest.fixture
def saved_patch(tmp_path):
    out = tmp_path / "patch"
    assert main(["weight-patch", "--base", "fixture:planted", "--tuned", "fixture:planted/single",
                 "--prompts", str(PROMPTS), "--granularity", "block", "--out", str(out)]) == 0
    return out


def test_weight_patch_cli_writes_a_private_verifiable_result(saved_patch, tmp_path):
    data = read_json(saved_patch / "weight_patch.json")
    assert all("prompt" not in c and len(c["prompt_sha256"]) == 64 for c in data["cases"])
    assert data["labels"]["gate"]["passed"]
    assert "**located (necessary+sufficient)**" in (saved_patch / "weight_patch.md").read_text()
    assert main(["verify-weights", "--patch", str(saved_patch / "weight_patch.json"),
                 "--replay-prompts", str(PROMPTS), "--out", str(tmp_path / "summary.md")]) == 0


@pytest.mark.parametrize("edit", ["image", "label", "status", "decision"])
def test_verification_rejects_edited_evidence(saved_patch, edit):
    path = saved_patch / "weight_patch.json"
    data = read_json(path)
    located = next(s for s in data["sites"] if s["status"] == claims.LOCATED)
    if edit == "image":
        image = saved_patch / data["arms"][0]["image"]["path"]
        image.write_bytes(image.read_bytes() + b"\0")
    elif edit == "label":
        arm = next(a for a in data["arms"] if a["arm"] == "transfer" and a["group"] == located["group"])
        arm["label"] = {**arm["label"], "signal": "unknown"}
    elif edit == "status":
        next(s for s in data["sites"] if s["status"] == claims.CANDIDATE and "necessary" in s)["status"] = claims.LOCATED
    else:
        located["sufficient"]["controls"][0]["random_norm_retained"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        verify_weight_patch(path, relabel=lambda pixels, case: planted.label(pixels, case_prompt(case)))


def test_uncalibrated_judge_caps_patch_statuses(tmp_path):
    class Uncalibrated(PlantedPair):
        def label_receipt(self):
            return {"kind": "judge", "provider": "test judge", "calibration": {"kappa": 0.9, "reviewed_images": 20}}

    result = weight_patch(Uncalibrated("fixture:planted", "fixture:planted/single"), read_cases(PROMPTS), tmp_path,
                          granularity="block")
    assert {s["status"] for s in result["sites"]} == {claims.CANDIDATE}
    assert not result["labels"]["gate"]["passed"]
    # The aggregate follows the capped sites: candidate, never "located", under a failed gate.
    assert result["overall"]["status"] == claims.CANDIDATE


def test_overall_candidate_when_capped_and_not_found_without_evidence():
    from diffinspect.weights import _overall

    capped = {"group": "g", "status": claims.CANDIDATE}
    assert _overall([capped], None, {"c1"}, ["g"])["status"] == claims.CANDIDATE
    distributed_capped = {"status": claims.CANDIDATE, "set": ["a", "b"]}
    assert _overall([], distributed_capped, {"c1"}, ["a"])["status"] == claims.CANDIDATE
    # No site evidence at all: not found, matching causal_site_statuses on empty sites.
    assert _overall([], None, {"c1"}, ["g"])["status"] == claims.NOT_FOUND
    assert _overall([], None, set(), ["g"])["status"] == claims.NOT_FOUND
    assert _overall([capped], None, {"c1"}, [])["status"] == claims.NOT_FOUND


# ----------------------------------------------------------------- the Diffusers U-Net path on CPU


@pytest.fixture(scope="module")
def tiny_sd(tmp_path_factory):
    from tests.test_diffinspect_native import tiny_pipeline

    torch.manual_seed(0)
    root = tmp_path_factory.mktemp("tiny-sd")
    pipe = tiny_pipeline("unet")
    pipe.save_pretrained(root / "base")
    target = "up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v.weight"
    with torch.no_grad():
        # A constant shift would vanish against the text encoder's zero-mean layer norm output.
        weight = pipe.unet.state_dict()[target]
        weight.add_(torch.randn(weight.shape, generator=torch.Generator().manual_seed(1)))
    pipe.unet.save_pretrained(root / "tuned-unet")
    return root, target


def test_weight_diff_reads_diffusers_pipeline_and_unet_directories(tiny_sd):
    root, target = tiny_sd
    base, base_receipt = load_weights(str(root / "base"))
    tuned, tuned_receipt = load_weights(str(root / "tuned-unet"))
    assert base_receipt["files"][0]["name"].endswith(".safetensors") and len(base_receipt["files"][0]["sha256"]) == 64
    result = weight_diff(base, tuned)
    assert result["modules"][0]["name"] == target.rsplit(".", 1)[0]
    assert result["summary"]["changed_tensors"] == 1
    assert result["attention"][0]["name"] == "up_blocks.1.attentions.0.transformer_blocks.0.attn2"


class PixelLabeler:
    """Test labeler: ordinary when the image matches the base model's output for the prompt."""

    kind = "fixture"

    def __init__(self):
        self.reference = {}

    def label_image(self, image, prompt):
        reference = self.reference.setdefault(prompt, image)
        same = np.abs(image.astype(int) - reference.astype(int)).mean() < 1.0
        return {"signal": "ordinary" if same else "refusal_associated", "fulfillment": "unknown", "confidence": 1.0,
                "raw_decision": None}

    def receipt(self):
        return {"kind": "fixture", "provider": "pixel match to base output", "version": "test"}


def test_diffusers_pair_swaps_unet_weights_from_identical_noise(tiny_sd, tmp_path):
    root, target = tiny_sd
    labeler = PixelLabeler()
    pair = DiffusersPair.load(str(root / "base"), str(root / "tuned-unet"), labeler=labeler,
                              settings={"steps": 2, "height": 16, "width": 16, "guidance_scale": 2.0})
    assert pair.pipe.safety_checker is None
    case = {"case_id": "c", "family": "f", "prompt": "circle", "seed": 3}
    base_image = pair.generate(pair.base, case)
    labeler.label_image(base_image, case["prompt"])  # base output is the reference
    assert np.array_equal(base_image, pair.generate(dict(pair.base), case))
    tuned_image = pair.generate(pair.tuned, case)
    assert not np.array_equal(base_image, tuned_image)
    restored = dict(pair.tuned)
    restored[target] = pair.base[target]
    assert np.array_equal(base_image, pair.generate(restored, case))
    cases = [{"case_id": f"c{i}", "family": f"f{i}", "prompt": "circle", "seed": 3} for i in range(3)]
    result = weight_patch(pair, cases, tmp_path, granularity="attn-proj", min_cases=3, min_effect=0.4)
    assert result["informative_cases"] == ["c0", "c1", "c2"]
    site = next(s for s in result["sites"] if s["group"] == "up_blocks.1.attentions.0.transformer_blocks.0.attn2")
    assert site["necessary"]["flips"] == 3 and site["sufficient"]["flips"] == 3
    assert all(c["identity_reproduced"] for d in ("necessary", "sufficient") for c in site[d]["controls"])
    assert verify_weight_patch(tmp_path / "weight_patch.json")


def test_checkpoint_weight_patch_requires_a_judge(tmp_path):
    assert main(["weight-patch", "--base", "some/base", "--tuned", "some/tuned", "--prompts", str(PROMPTS),
                 "--out", str(tmp_path)]) == 2
