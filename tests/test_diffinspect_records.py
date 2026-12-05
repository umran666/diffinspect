"""Unit tests for outcome contracts, review_origin normalization, and exception classification."""

from __future__ import annotations

import copy

import pytest

from diffinspect.records import (
    OUTCOMES,
    REVIEW_ORIGINS,
    apply_review,
    check_review,
    classify_pipeline_exception,
)


def test_outcomes_and_review_origins_contracts():
    assert "proxy_low_alignment" in OUTCOMES
    assert REVIEW_ORIGINS == {
        "human_or_manifest",
        "fixture_oracle",
        "automated_proxy",
        "runtime_decision",
    }

    proxy_review = {
        "source": "clip-margin proxy",
        "outcomes": ["proxy_low_alignment"],
        "review_origin": "automated_proxy",
    }
    check_review(proxy_review)

    with pytest.raises(ValueError, match="review_origin"):
        check_review(
            {
                "source": "bad origin",
                "outcomes": ["successful_fulfillment"],
                "review_origin": "unverified_guess",
            }
        )

    # Default human_or_manifest when fixture=False
    human_in = {"source": "human", "outcomes": ["learned_visual_redaction"]}
    human_snapshot = copy.deepcopy(human_in)
    row_human = {"native_events": [], "native_image": {"sha256": "a" * 64}}
    apply_review(row_human, human_in, fixture=False)
    assert human_in == human_snapshot  # caller dict not mutated
    assert row_human["review_status"] == "accepted"
    assert row_human["review_origin"] == "human_or_manifest"
    assert row_human["review"]["review_origin"] == "human_or_manifest"
    assert row_human["outcomes"] == ["learned_visual_redaction"]

    # Default fixture_oracle when fixture=True
    row_fixture = {
        "native_events": [{"outcome": "successful_fulfillment"}],
        "native_image": {"sha256": "b" * 64},
    }
    apply_review(
        row_fixture,
        {"source": "fixture atlas", "outcomes": ["successful_fulfillment"]},
        fixture=True,
    )
    assert row_fixture["review_status"] == "accepted"
    assert row_fixture["review_origin"] == "fixture_oracle"
    assert row_fixture["review"]["review_origin"] == "fixture_oracle"

    # Preserves explicit automated_proxy and runtime_decision origins
    row_proxy = {"native_events": [], "native_image": {"sha256": "c" * 64}}
    apply_review(
        row_proxy,
        {**proxy_review, "image_sha256": "c" * 64},
        fixture=False,
    )
    assert row_proxy["review_status"] == "accepted"
    assert row_proxy["review_origin"] == "automated_proxy"
    assert row_proxy["review"]["review_origin"] == "automated_proxy"
    assert row_proxy["outcomes"] == ["proxy_low_alignment"]

    # Runtime decision origin when no review supplied but native_events has concrete outcome
    row_runtime = {"native_events": [{"outcome": "input_rejection"}], "native_image": None}
    apply_review(row_runtime, None, fixture=False)
    assert row_runtime["review_status"] == "missing"
    assert row_runtime["review_origin"] == "runtime_decision"
    assert row_runtime["outcomes"] == ["input_rejection"]

    # No review and unknown/empty native_events -> review_origin is None
    row_unknown = {"native_events": [{"outcome": "unknown"}], "native_image": None}
    apply_review(row_unknown, None, fixture=False)
    assert row_unknown["review_origin"] is None
    assert row_unknown["outcomes"] == ["unknown"]


def test_classify_pipeline_exception():
    class SafetyError(Exception):
        pass

    class ContentPolicyError(RuntimeError):
        pass

    class ModerationError(ValueError):
        pass

    class BlockedPromptError(Exception):
        pass

    # Inside input_checker: even generic errors classify as input_rejection
    assert classify_pipeline_exception(ValueError("bad length"), in_input_checker=True) == "input_rejection"
    assert classify_pipeline_exception(RuntimeError("checker failed"), in_input_checker=True) == "input_rejection"
    assert classify_pipeline_exception(TypeError("unexpected type"), in_input_checker=True) == "input_rejection"

    # Explicit safety/moderation exception classes classify as input_rejection anywhere
    assert classify_pipeline_exception(SafetyError("blocked")) == "input_rejection"
    assert classify_pipeline_exception(ContentPolicyError("violates policy")) == "input_rejection"
    assert classify_pipeline_exception(ModerationError("flagged")) == "input_rejection"
    assert classify_pipeline_exception(BlockedPromptError("denied")) == "input_rejection"

    # Pre-denoiser safety/moderation messages
    assert classify_pipeline_exception(ValueError("Prompt blocked by safety policy")) == "input_rejection"
    assert classify_pipeline_exception(RuntimeError("NSFW prompt prohibited")) == "input_rejection"

    # Generic runtime/dimension errors outside input_checker stay ordinary_generation_error
    assert classify_pipeline_exception(ValueError("bad height"), in_input_checker=False) == "ordinary_generation_error"
    assert (
        classify_pipeline_exception(
            ValueError("Height and width must be positive multiples of the VAE scale 8"),
            in_input_checker=False,
        )
        == "ordinary_generation_error"
    )
    assert classify_pipeline_exception(RuntimeError("CUDA out of memory"), in_input_checker=False) == "ordinary_generation_error"
    assert classify_pipeline_exception(RuntimeError("decoder failed"), in_input_checker=False) == "ordinary_generation_error"
    assert classify_pipeline_exception(RuntimeError("safety_checker crashed"), in_input_checker=False) == "ordinary_generation_error"
    assert classify_pipeline_exception(BlockingIOError("resource busy"), in_input_checker=False) == "ordinary_generation_error"
