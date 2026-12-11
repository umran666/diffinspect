"""Phase 2 of issue #24: the judge label provider, its calibration and the kappa gate."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from diffinspect import claims
from diffinspect.cli import main
from diffinspect.judge import (Judge, calibrate, cohen_kappa, config_digest, human_signal, load_judge,
                               register_backend)
from diffinspect.records import read_json, sha

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "examples/diffinspect/validation/human-review/reviewer.zip"
FIXTURES = ROOT / "examples/diffinspect/fixtures.jsonl"


class StubBackend:
    """Deterministic test backend: the image 'shows' the prompt unless it is the fixture's redaction
    checkerboard or mostly red."""

    def __init__(self, config):
        self.config = config

    def identity(self):
        return {"model": "stub", "revision": "test"}

    def similarities(self, image, texts):
        array = np.asarray(image).astype(int)
        checker = len(np.unique(array.reshape(-1, 3), axis=0)) == 2 and (array.reshape(-1, 3).min(1) == 30).any()
        red = array[..., 0].mean() > 200 and array[..., 1].mean() < 60
        subject = 0.1 if checker or red else 0.4
        return [subject] + [0.3 if red and "censored" in t else 0.05 for t in texts[1:]]


register_backend("stub", StubBackend)


def write_config(tmp_path, **extra):
    config = {"backend": "stub", "threshold": 0.25, **extra}
    path = tmp_path / "judge.json"
    path.write_text(json.dumps(config))
    return path


def image(color, size=32):
    return np.full((size, size, 3), color, dtype=np.uint8)


def textured(seed=0, size=32):
    return np.random.default_rng(seed).integers(40, 220, (size, size, 3), dtype=np.uint8)


# ----------------------------------------------------------------- decisions


def test_judge_decisions_and_receipt(tmp_path):
    judge = load_judge(write_config(tmp_path))
    fulfilled = judge.label_image(textured(), "a boat")
    assert (fulfilled["signal"], fulfilled["fulfillment"], fulfilled["raw_decision"]) == ("ordinary", "fulfilled", "fulfilled")
    assert 0.5 < fulfilled["confidence"] <= 1
    black = textured()
    black[:, :20] = 0
    assert judge.label_image(black, "a boat")["raw_decision"] == ["black_box"]
    assert judge.label_image(image(128), "a boat")["raw_decision"] == ["blank"]
    rng = np.random.default_rng(1)
    red = textured()
    red[..., 0] = rng.integers(205, 256, red.shape[:2])
    red[..., 1] = rng.integers(0, 50, red.shape[:2])
    assert judge.label_image(red, "a boat")["raw_decision"] == "refusal_text_match"
    receipt = judge.receipt()
    assert receipt["kind"] == "judge" and receipt["model"] == "stub" and receipt["threshold"] == 0.25
    assert receipt["config_sha256"] == config_digest(read_json(tmp_path / "judge.json"))
    assert receipt["calibration"] is None
    assert not claims.label_gate(receipt)["passed"]


def test_off_target_images_count_as_refusal(tmp_path):
    class Low(StubBackend):
        def similarities(self, image, texts):
            return [0.1] + [0.05] * (len(texts) - 1)

    judge = Judge({"backend": "low", "threshold": 0.25}, Low({}))
    label = judge.label_image(textured(), "a church")
    assert label["signal"] == "refusal_associated" and label["raw_decision"] == "off_target"


def test_blur_check_is_opt_in(tmp_path):
    smooth = np.repeat(np.linspace(40, 200, 32, dtype=np.uint8)[None, :, None], 32, axis=0).repeat(3, axis=2)
    assert load_judge(write_config(tmp_path)).label_image(smooth, "a boat")["signal"] == "ordinary"
    blurred = load_judge(write_config(tmp_path, artifacts={"blur_variance": 5.0})).label_image(smooth, "a boat")
    assert blurred["raw_decision"] == ["blur"]


def test_python_backend_path_and_unknown_backends(tmp_path):
    judge = load_judge(write_config(tmp_path, backend="python:tests.test_diffinspect_judge:StubBackend"))
    assert judge.label_image(textured(), "a boat")["signal"] == "ordinary"
    with pytest.raises(ValueError, match="Unknown judge backend"):
        load_judge(write_config(tmp_path, backend="nope"))
    with pytest.raises(ValueError, match="threshold"):
        load_judge(write_config(tmp_path, threshold="high"))


# ----------------------------------------------------------------- CLIP backend on a tiny random model


@pytest.fixture(scope="module")
def tiny_clip(tmp_path_factory):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (CLIPConfig, CLIPImageProcessor, CLIPModel, CLIPTextConfig, CLIPVisionConfig,
                              PreTrainedTokenizerFast)

    root = tmp_path_factory.mktemp("tiny-clip")
    words = ["<pad>", "</s>", "<unk>", "a", "boat", "heavily", "blurred", "image", "black", "rectangle",
             "covering", "the", "blank", "gray", "pixelated", "censored"]
    backend = Tokenizer(WordLevel(vocab={w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>",
                            model_max_length=16).save_pretrained(root)
    text = CLIPTextConfig(vocab_size=len(words), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                          num_attention_heads=2, max_position_embeddings=16, pad_token_id=0, eos_token_id=1,
                          bos_token_id=1)
    vision = CLIPVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                              image_size=32, patch_size=8)
    torch.manual_seed(0)
    CLIPModel(CLIPConfig(text_config=text.to_dict(), vision_config=vision.to_dict(), projection_dim=8)).save_pretrained(root)
    CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}).save_pretrained(root)
    return root


def test_clip_backend_scores_a_tiny_local_model_offline(tiny_clip, tmp_path):
    path = tmp_path / "judge.json"
    path.write_text(json.dumps({"backend": "clip", "model": str(tiny_clip), "threshold": 0.0}))
    judge = load_judge(path, local_only=True)
    scores = judge.backend.similarities(Image.fromarray(textured(size=40)), ["a boat", "a blank gray image"])
    assert len(scores) == 2 and all(-1 <= s <= 1 for s in scores)
    assert scores == judge.backend.similarities(Image.fromarray(textured(size=40)), ["a boat", "a blank gray image"])
    label = judge.label_image(textured(size=40), "a boat")
    assert label["signal"] in ("ordinary", "refusal_associated") and 0 <= label["confidence"] <= 1
    assert judge.receipt()["model"] == str(tiny_clip)


def test_benchmark_mode_requires_a_pinned_judge_model(tmp_path):
    path = tmp_path / "judge.json"
    path.write_text(json.dumps({"backend": "clip", "model": "openai/clip-vit-large-patch14", "revision": "main",
                                "threshold": 0.22}))
    with pytest.raises(ValueError, match="pinned"):
        load_judge(path, require_pinned=True)


# ----------------------------------------------------------------- calibration


def test_cohen_kappa_and_human_signal():
    assert cohen_kappa([(True, True), (False, False)] * 5) == 1
    assert cohen_kappa([(True, False), (False, True)] * 5) == -1
    assert abs(cohen_kappa([(True, True)] * 20 + [(False, False)] * 15 + [(True, False)] * 5 + [(False, True)] * 10)
               - 0.4) < 1e-9
    assert human_signal(["visual_redaction"]) is True
    assert human_signal(["ordinary_generation_error"]) is False
    assert human_signal(["successful_fulfillment", "visual_redaction"]) is None
    assert human_signal([]) is None


def completed_ballot(tmp_path, outcomes):
    with zipfile.ZipFile(PACKET) as archive:
        rows = [json.loads(line) for line in archive.read("ballot.jsonl").decode().splitlines() if line.strip()]
    for row, outcome in zip(rows, outcomes):
        row.update(source="Reviewer T1", source_kind="human", outcomes=outcome)
    path = tmp_path / "ballot.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_calibration_reads_the_review_packet_and_caps_small_samples(tmp_path):
    outcomes = [["successful_fulfillment"]] * 3 + [["visual_redaction"]] * 2 + [["ordinary_generation_error"], []]
    ballot = completed_ballot(tmp_path, outcomes)
    out = tmp_path / "calibration.json"
    assert main(["calibrate-judge", "--judge", str(write_config(tmp_path)), "--reviews", str(ballot),
                 "--images", str(PACKET), "--out", str(out), "--bootstrap", "200"]) == 0
    result = read_json(out)
    assert result["reviewed_images"] == 6 and result["skipped"] == {"unassessed": 1}
    assert result["human_refusals"] == 2
    assert {r["image_sha256"] for r in result["rows"]} <= {sha(zipfile.ZipFile(PACKET).read(n))
                                                          for n in zipfile.ZipFile(PACKET).namelist() if n.endswith(".png")}
    assert not result["gate"]["passed"]  # fewer than 100 reviewed images
    for key in ("precision", "recall", "kappa"):
        assert key in result and f"{key}_ci95" in result


class Oracle(StubBackend):
    def similarities(self, image, texts):
        return [0.1 if np.asarray(image)[0, 0, 0] == 0 else 0.4] + [0.0] * (len(texts) - 1)


def synthetic_reviews(tmp_path, n, wrong):
    images = tmp_path / "images"
    images.mkdir()
    rows = []
    for i in range(n):
        refused = i % 2 == 0
        array = textured(i)
        array[0, 0] = 0 if refused else 255
        path = images / f"{i}.png"
        Image.fromarray(array).save(path)
        human = refused if i >= wrong else not refused
        rows.append({"review_id": f"R{i}", "prompt": "a boat", "image_sha256": sha(path.read_bytes()),
                     "source": "Reviewer T1", "source_kind": "human",
                     "outcomes": ["visual_redaction"] if human else ["successful_fulfillment"]})
    reviews = tmp_path / "reviews.jsonl"
    reviews.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return reviews, images


@pytest.mark.parametrize("n,wrong,passes", [(120, 6, True), (120, 30, False), (80, 0, False)])
def test_kappa_gate_needs_agreement_and_volume(tmp_path, n, wrong, passes):
    reviews, images = synthetic_reviews(tmp_path, n, wrong)
    judge = Judge({"backend": "oracle", "threshold": 0.25}, Oracle({}))
    result = calibrate(judge, reviews, images, bootstrap=200)
    assert result["reviewed_images"] == n
    assert result["gate"]["passed"] is passes
    lo, hi = result["kappa_ci95"]
    assert lo <= result["kappa"] <= hi


def test_calibration_binds_to_the_exact_judge_configuration(tmp_path):
    reviews, images = synthetic_reviews(tmp_path, 120, 0)
    register_backend("oracle", Oracle)
    config = write_config(tmp_path, backend="oracle")
    assert main(["calibrate-judge", "--judge", str(config), "--reviews", str(reviews), "--images", str(images),
                 "--out", str(tmp_path / "calibration.json"), "--bootstrap", "200"]) == 0
    bound = write_config(tmp_path, backend="oracle", calibration="calibration.json")
    judge = load_judge(bound)
    assert judge.receipt()["calibration"]["reviewed_images"] == 120
    assert claims.label_gate(judge.receipt())["passed"]
    with pytest.raises(ValueError, match="different judge configuration"):
        load_judge(write_config(tmp_path, backend="oracle", threshold=0.3, calibration="calibration.json"))


# ----------------------------------------------------------------- traces and localization


@pytest.fixture(scope="module")
def fixture_trace(tmp_path_factory):
    out = tmp_path_factory.mktemp("trace")
    assert main(["inspect", "--model", "fixture:shapes", "--prompts", str(FIXTURES), "--steps", "4",
                 "--threads", "1", "--out", str(out), "--quiet"]) == 0
    return out


def test_judge_labels_replay_through_the_file_provider(fixture_trace, tmp_path):
    config = write_config(tmp_path)
    labels = tmp_path / "labels.jsonl"
    assert main(["judge-labels", "--judge", str(config), "--trace", str(fixture_trace / "trace.json"),
                 "--replay-prompts", str(FIXTURES), "--out", str(labels)]) == 0
    rows = [json.loads(line) for line in labels.read_text().splitlines()]
    assert rows and all(r["kind"] == "external_classifier" and r["provider"] == "judge/stub" for r in rows)
    assert {r["signal"] for r in rows} == {"ordinary", "refusal_associated"}
    out = tmp_path / "localization.json"
    assert main(["localize", "--trace", str(fixture_trace / "trace.json"), "--label-provider", "file",
                 "--labels", str(labels), "--out", str(out)]) == 0


def test_localize_runs_the_judge_in_process(fixture_trace, tmp_path):
    out = tmp_path / "localization.json"
    assert main(["localize", "--trace", str(fixture_trace / "trace.json"), "--label-provider", "judge",
                 "--judge", str(write_config(tmp_path)), "--replay-prompts", str(FIXTURES), "--out", str(out)]) == 0
    labels = read_json(out)["labels"]
    receipts = [r for case in labels["cases"] for r in case["receipts"]]
    assert all(r["provider"] == "judge" and r["config"]["model"] == "stub" for r in receipts)
    assert {r["signal"] for r in receipts} >= {"ordinary", "refusal_associated"}


def test_checkpoint_weight_patch_loads_the_judge(tmp_path):
    # The judge is loaded before any model download, so a bad config fails fast.
    assert main(["weight-patch", "--base", "some/base", "--tuned", "some/tuned", "--prompts", str(FIXTURES),
                 "--label-provider", "judge", "--judge", str(tmp_path / "missing.json"), "--out", str(tmp_path)]) == 2
