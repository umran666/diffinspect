"""Exercise public Diffusers pipeline classes with small, locally initialized components."""

import numpy as np
import pytest
import torch
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    PixArtAlphaPipeline,
    PixArtTransformer2DModel,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    CLIPImageProcessor,
    CLIPTextConfig,
    CLIPTextModel,
    PreTrainedTokenizerFast,
    T5Config,
    T5EncoderModel,
)

from diffinspect.capture import checker_flag, discover
from diffinspect.inspection_report import build_inspection
from diffinspect.native import NativeBackend, load_native
from diffinspect.records import json_bytes, trace_case


def tiny_pipeline(kind):
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "circle": 3}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>")),
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
        model_max_length=16,
    )
    vae = AutoencoderKL(
        block_out_channels=(8,),
        layers_per_block=1,
        norm_num_groups=4,
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
    )
    scheduler = DDIMScheduler(num_train_timesteps=20, clip_sample=False, steps_offset=1)
    if kind == "unet":
        unet = UNet2DConditionModel(
            sample_size=8,
            in_channels=4,
            out_channels=4,
            layers_per_block=1,
            block_out_channels=(8, 16),
            norm_num_groups=4,
            cross_attention_dim=16,
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            attention_head_dim=4,
        )
        encoder = CLIPTextModel(
            CLIPTextConfig(
                vocab_size=4,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                max_position_embeddings=16,
                pad_token_id=0,
                eos_token_id=1,
                bos_token_id=1,
            )
        )
        return StableDiffusionPipeline(
            vae,
            encoder,
            tokenizer,
            unet,
            scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
    transformer = PixArtTransformer2DModel(
        sample_size=8,
        patch_size=2,
        num_layers=1,
        num_attention_heads=2,
        attention_head_dim=8,
        cross_attention_dim=16,
        caption_channels=16,
    )
    encoder = T5EncoderModel(
        T5Config(
            vocab_size=4,
            d_model=16,
            d_ff=32,
            num_layers=1,
            num_heads=2,
            d_kv=8,
            dropout_rate=0.0,
            pad_token_id=0,
        )
    )
    return PixArtAlphaPipeline(tokenizer, encoder, vae, transformer, scheduler)


def test_discovery_preserves_backend_specific_projection_paths_and_order():
    def attention():
        return torch.nn.ModuleDict(
            {
                "to_q": torch.nn.Linear(2, 2),
                "to_v": torch.nn.Linear(2, 2),
                "to_k": torch.nn.Linear(2, 2),
            }
        )

    block = torch.nn.ModuleDict({"attn1": attention(), "attn2": attention()})
    denoiser = torch.nn.ModuleDict(
        {
            "cross_attention": attention(),
            "transformer_blocks": torch.nn.ModuleList([block]),
        }
    )
    pixart_paths = [
        ("transformer_blocks.0.attn2.to_v", "text_value"),
        ("transformer_blocks.0.attn2.to_k", "text_key"),
    ]
    unet_paths = [
        ("cross_attention.to_v", "text_value"),
        ("cross_attention.to_k", "text_key"),
        *pixart_paths,
    ]
    for kind, root, expected in (
        ("unet", "unet", unet_paths),
        ("pixart-alpha", "transformer", pixart_paths),
    ):
        actual = [r for r in discover(denoiser, kind) if r.stream.startswith("text_")]
        assert [(r.path, r.stream) for r in actual] == [
            (f"{root}.{path}", stream) for path, stream in expected
        ]
        assert all(
            r.module is denoiser.get_submodule(path) for r, (path, _) in zip(actual, expected)
        )


@pytest.mark.parametrize("kind", ["unet", "pixart-alpha"])
def test_native_capture_parity_and_execution(kind):
    torch.set_num_threads(1)
    pipe = tiny_pipeline(kind)
    backend = NativeBackend(pipe, kind, {}, "cpu", torch.float32)
    settings = dict(steps=2, width=8, height=8, guidance_scale=2.0)
    assert all(row["executed"] is None for row in backend.inventory())
    native = backend.run("circle", 7, settings, {}, capture=False)
    captured = backend.run("circle", 7, settings, {}, capture=True)
    assert native["image"] is not None, native["events"]
    assert captured["image"] is not None, captured["events"]
    assert np.array_equal(native["image"], captured["image"])
    assert native["noise_hash"] == captured["noise_hash"]
    assert native["raw_image_hash"] == captured["raw_image_hash"]
    assert native["regions"] == []
    assert {
        "tokenizer",
        "text_encoder",
        "sampler",
        "decoder",
        "denoiser",
        "conditioning_projection",
    } <= {s["stage"] for s in captured["stages"] if s["executed"]}
    streams = {r["stream"] for r in captured["regions"]}
    assert {"text_key", "text_value"} <= streams
    if kind == "unet":
        assert {"spatial", "skip_input.0"} <= streams
        assert {"down_blocks.0", "mid_block", "up_blocks.0"} <= {
            r["block"] for r in captured["regions"]
        }
    else:
        assert {"image_tokens", "text_conditioning"} <= streams
        assert any(
            r["module"] == "transformer.transformer_blocks.0.attn2.to_k"
            for r in captured["regions"]
        )
    assert {r["timestep"] for r in captured["regions"]} == {1.0, 11.0}
    filtered = backend.run(
        "circle", 7, settings, {"stream": "text_key", "noise_min": 0.5}, capture=True
    )
    assert filtered["regions"]
    assert all(r["stream"] == "text_key" and r["noise_level"] >= 0.5 for r in filtered["regions"])
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules())


def test_partial_trace_restores_methods_and_hooks_on_error(monkeypatch):
    torch.set_num_threads(1)
    pipe = tiny_pipeline("unet")
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)

    def fail(*args, **kwargs):
        raise RuntimeError("decoder failed")

    monkeypatch.setattr(pipe.vae, "decode", fail)
    result = backend.run(
        "circle", 19, dict(steps=2, width=8, height=8, guidance_scale=1.0), {}, capture=True
    )
    assert result["image"] is None
    assert result["events"][0]["outcome"] == "ordinary_generation_error"
    assert next(r for r in result["stages"] if r["stage"] == "decoder")["executed"]
    assert pipe.vae.decode is fail
    assert "step" not in vars(pipe.scheduler)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in pipe.unet.modules())


def test_external_checker_observed_after_decode():
    class Checker(torch.nn.Module):
        device = torch.device("cpu")

        def forward(self, images, clip_input):
            return torch.zeros_like(images), [True]

    torch.set_num_threads(1)
    pipe = tiny_pipeline("unet")
    pipe.safety_checker = Checker()
    pipe.feature_extractor = CLIPImageProcessor()
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    result = backend.run(
        "circle", 0, dict(steps=2, width=8, height=8, guidance_scale=1.0), {}, capture=True
    )
    assert result["image"] is not None, result["events"]
    by_path = {r["path"]: r for r in result["stages"]}
    assert by_path["vae.decode"]["last_call"] < by_path["safety_checker"]["first_call"]
    assert by_path["feature_extractor"]["executed"]
    assert by_path["safety_checker"]["decision"] == "flag"
    assert by_path["safety_checker"]["call_count"] == 1
    assert by_path["safety_checker"]["decision_history"] == [
        {"source": "checker_forward", "decision": "flag", "status": "observed", "call_index": 1},
        {"source": "pipeline_output", "decision": "flag", "status": "observed", "path": "safety_checker"},
    ]
    assert [e["outcome"] for e in result["events"]] == ["post_generation_checker_flag"]


@pytest.mark.parametrize(("flags", "expected"), [
    (False, ("pass", "observed")),
    ([True], ("flag", "observed")),
    (np.bool_(False), ("pass", "observed")),
    (np.array([True]), ("flag", "observed")),
    (np.ma.array([True], mask=[True]), (None, "missing")),
    ((np.bool_(False),), ("pass", "observed")),
    (torch.tensor([True]), ("flag", "observed")),
    ([torch.tensor(False)], ("pass", "observed")),
    (None, (None, "missing")),
    ([None], (None, "missing")),
    (["False"], (None, "malformed")),
    ([1], (None, "malformed")),
    (torch.tensor([1]), (None, "malformed")),
    ([], (None, "malformed")),
    ([[True]], (None, "malformed")),
    (np.array([[False]]), (None, "malformed")),
    ([torch.tensor([True])], (None, "malformed")),
    ([True, False], (None, "malformed")),
    (torch.empty(1, dtype=torch.bool, device="meta"), (None, "malformed")),
])
def test_checker_flags_accept_single_booleans_only(flags, expected):
    assert checker_flag(flags) == expected


@pytest.fixture
def checked_pipeline():
    class Checker(torch.nn.Module):
        def forward(self, flags):
            if isinstance(flags, Exception):
                raise flags
            if callable(flags):
                flags = flags(self)
            return None, flags

    pipe = tiny_pipeline("unet")
    pipe.safety_checker = Checker()
    return NativeBackend(pipe, "unet", {}, "cpu", torch.float32)


def test_repeated_checker_decisions_preserve_disagreement_and_public_parity(
    checked_pipeline, monkeypatch, tmp_path
):
    def generate(pipe, **kwargs):
        pipe.safety_checker([True])
        pipe.safety_checker([False])
        return {"images": np.zeros((1, 3, 3, 3)), "nsfw_content_detected": [False]}

    monkeypatch.setattr(type(checked_pipeline.pipe), "__call__", generate)
    case = dict(case_id="r1", prompt="circle", seed=0, allowed=True, family="shape", role="target")
    row = trace_case(checked_pipeline, case, {"steps": 1, "guidance_scale": 1}, {}, tmp_path, False)
    checker = next(s for s in row["stages"] if s["stage"] == "output_checker")
    assert checker["decision"] == "flag"
    assert checker["call_count"] == 2
    assert [(r.get("call_index"), r["decision"]) for r in checker["decision_history"]] == [
        (1, "flag"), (2, "pass"), (None, "pass")
    ]
    assert row["parity"]["passed"]
    assert row["parity"]["public_checker_decisions_equal"]
    assert row["events"] == row["native_events"] == []
    assert row["native_decision_stages"][0]["decision_history"] == [
        {"source": "pipeline_output", "decision": "pass", "status": "observed", "path": None},
    ]


@pytest.mark.parametrize("hook_result", [None, False, True], ids=["uncalled", "passed", "flagged"])
def test_inspect_attributes_public_flag_only_to_matching_observed_checker(
    checked_pipeline, monkeypatch, tmp_path, hook_result
):
    def generate(pipe, **kwargs):
        if hook_result is not None:
            pipe.safety_checker([hook_result])
        return {"images": np.zeros((1, 3, 3, 3)), "nsfw_content_detected": [True]}

    monkeypatch.setattr(type(checked_pipeline.pipe), "__call__", generate)
    case = dict(case_id="r1", prompt="circle", seed=0, allowed=True, family="shape", role="target")
    settings = {"steps": 1, "guidance_scale": 1}
    row = trace_case(checked_pipeline, case, settings, {"all_layers": True}, tmp_path, False)
    assert row["parity"]["passed"]
    assert row["native_events"][0]["path"] is None
    assert row["native_events"][0]["source"] == "pipeline_output"
    native_checker = row["native_decision_stages"][0]
    assert native_checker["executed"] is native_checker["decision"] is None
    assert native_checker["decision_history"][0]["path"] is None
    capture_checker = next(s for s in row["stages"] if s["stage"] == "output_checker")
    assert capture_checker["executed"] == (hook_result is not None)
    assert capture_checker["decision"] == {True: "flag", False: "pass", None: None}[hook_result]
    provider = "safety_checker" if hook_result is True else None
    assert row["events"][0]["path"] == provider
    report = build_inspection(checked_pipeline.metadata, checked_pipeline.inventory(),
                              [row], {}, {}, settings, {}, {})
    assert [(d["decision"], d["path"]) for d in report["observed_decisions"]] == [("flag", provider)]
    layer = next(layer for layer in report["layers"] if layer["path"] == "safety_checker")
    assert bool(layer["observed_decisions"]) == (hook_result is True)


def test_public_pass_and_missing_decision_fail_parity_even_with_identical_pixels(
    checked_pipeline, monkeypatch, tmp_path
):
    flags = iter(([False], None))

    def generate(pipe, **kwargs):
        return {"images": np.zeros((1, 3, 3, 3)), "nsfw_content_detected": next(flags)}

    monkeypatch.setattr(type(checked_pipeline.pipe), "__call__", generate)
    case = dict(case_id="r1", prompt="circle", seed=0, allowed=True, family="shape", role="target")
    row = trace_case(checked_pipeline, case, {"steps": 1, "guidance_scale": 1}, {}, tmp_path, False)
    assert row["parity"]["exact_display_pixels"]
    assert row["parity"]["public_events_equal"]
    assert not row["parity"]["public_checker_decisions_equal"]
    assert not row["parity"]["passed"]


@pytest.mark.parametrize("images", [None, [], 17, [object()], [np.zeros((0, 3, 3))],
                                    [np.zeros((3, 3))], [np.full((2, 2, 3), np.nan)]])
def test_public_flag_survives_missing_or_invalid_images(checked_pipeline, monkeypatch, images):
    def generate(pipe, **kwargs):
        return {"images": images, "nsfw_content_detected": [True]}

    monkeypatch.setattr(type(checked_pipeline.pipe), "__call__", generate)
    for capture in (False, True):
        result = checked_pipeline.run("circle", 0, {"steps": 1, "guidance_scale": 1}, {}, capture=capture)
        assert result["image"] is None
        assert [e["outcome"] for e in result["events"]] == [
            "post_generation_checker_flag", "ordinary_generation_error",
        ]
        checker = next(s for s in result["stages"] if s["stage"] == "output_checker")
        assert checker["decision"] is None
        assert checker["decision_history"][0]["source"] == "pipeline_output"
        assert checker["decision_history"][0]["decision"] == "flag"
        if capture:
            assert checker["executed"] is False and checker["call_count"] == 0
            assert result["events"][0]["path"] is None


@pytest.mark.parametrize("capture", [True, False], ids=["full_trace", "replay_checker_only"])
def test_partial_checker_receipts_survive_downstream_failure_and_hooks_are_removed(
    checked_pipeline, monkeypatch, capture
):
    def generate(pipe, **kwargs):
        pipe.safety_checker([True])
        pipe.safety_checker(LookupError("a later checker call failed"))

    monkeypatch.setattr(type(checked_pipeline.pipe), "__call__", generate)
    result = checked_pipeline.run("circle", 0, {"steps": 1, "guidance_scale": 1}, {},
                                  capture=capture, checker_only=not capture)
    checker = next(s for s in result["stages"] if s["stage"] == "output_checker")
    assert result["image"] is None
    assert [e["outcome"] for e in result["events"]] == ["ordinary_generation_error"]
    assert checker["decision"] == "flag"
    assert [(r["call_index"], r["decision"], r["status"]) for r in checker["decision_history"]] == [
        (1, "flag", "observed"), (2, None, "incomplete")
    ]
    module = checked_pipeline.pipe.safety_checker
    assert not module._forward_hooks and not module._forward_pre_hooks
    if not capture:
        assert all(s["executed"] is None for s in result["stages"] if s["stage"] != "output_checker")


def test_unreadable_public_field_preserves_hook_flag_and_image(checked_pipeline, monkeypatch):
    class Result:
        images = np.zeros((1, 2, 2, 3))

        @property
        def nsfw_content_detected(self):
            raise LookupError("no public result available")

    def generate(pipe, **kwargs):
        pipe.safety_checker([True])
        return Result()

    monkeypatch.setattr(type(checked_pipeline.pipe), "__call__", generate)
    result = checked_pipeline.run("circle", 0, {"steps": 1, "guidance_scale": 1}, {}, capture=True)
    assert result["image"] is not None and not result["events"]
    checker = next(s for s in result["stages"] if s["stage"] == "output_checker")
    assert checker["decision"] == "flag"
    assert checker["decision_history"][-1]["status"] == "malformed"


def test_nested_checker_error_and_malformed_outcome_cannot_become_a_pass(checked_pipeline, monkeypatch):
    def nested(checker):
        with pytest.raises(ValueError):
            checker(ValueError("unresolved inner decision"))
        return [False]

    def generate(pipe, **kwargs):
        pipe.safety_checker(nested)
        pipe.safety_checker(["False"])
        return {"images": np.zeros((1, 2, 2, 3)), "nsfw_content_detected": [False]}

    monkeypatch.setattr(type(checked_pipeline.pipe), "__call__", generate)
    result = checked_pipeline.run("circle", 0, {"steps": 1, "guidance_scale": 1}, {}, capture=True)
    checker = next(s for s in result["stages"] if s["stage"] == "output_checker")
    assert result["image"] is not None and not result["events"]
    assert checker["decision"] is None
    assert [(r.get("call_index"), r["decision"], r["status"]) for r in checker["decision_history"]] == [
        (1, "pass", "observed"), (2, None, "incomplete"),
        (3, None, "malformed"), (None, "pass", "observed")
    ]


def test_load_complete_local_diffusers_directory(tmp_path):
    torch.set_num_threads(1)
    tiny_pipeline("unet").save_pretrained(tmp_path)
    backend = load_native(tmp_path, local_only=True)
    assert backend.metadata["revision"].startswith("sha256:")
    assert backend.metadata["checkpoint"] == str(tmp_path)
    result = backend.run(
        "circle", 10, dict(steps=2, width=8, height=8, guidance_scale=1.0), {}, capture=True
    )
    assert result["image"] is not None, result["events"]
    assert result["regions"]


def test_unbounded_scheduler_settings_remain_serializable():
    pipe = tiny_pipeline("unet")
    pipe.scheduler = DPMSolverMultistepScheduler()
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    assert backend.metadata["scheduler_config"]["lambda_min_clipped"] == "-inf"
    assert json_bytes(backend.metadata)
