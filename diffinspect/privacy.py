"""Prompt disclosure at the CLI's persistence and model-output boundaries."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager, redirect_stderr, redirect_stdout

from .records import read_cases, sha


def digest_text(value):
    return sha(value.encode("utf-8"))


@contextmanager
def model_output(include_text):
    """Third-party pipelines can echo prompts through logging, print or warnings."""
    if include_text:
        yield
        return
    previous = logging.root.manager.disable
    with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink), redirect_stderr(sink):
        logging.disable(max(previous, logging.CRITICAL))
        try:
            yield
        finally:
            logging.disable(previous)


def private_review(review):
    if review is None:
        return None
    # Free-form annotations can quote either the request or a rewritten prompt.
    keep = ("source_kind", "outcomes", "schema_version", "image_sha256", "receipt_sha256",
            "checkpoint", "revision", "seed", "prompt_sha256")
    result = {k: review[k] for k in keep if k in review}
    source = review["source"]
    result["source"] = "sha256:" + digest_text(source)
    if "note" in review:
        result["note_sha256"] = digest_text(str(review["note"]))
    return result


def protect_run(row):
    prompt = row["prompt"]
    row["normalized_prompt_sha256"] = digest_text(" ".join(prompt.casefold().split()))
    row["prompt"] = "sha256:" + row["prompt_sha256"]
    for name in ("review", "submitted_review"):
        row[name] = private_review(row.get(name))
    for name in ("native_events", "events"):
        for event in row.get(name, ()):
            if "detail" in event:
                event["detail_sha256"] = digest_text(str(event.pop("detail")))
    for stage in [*row.get("stages", ()), *row.get("native_decision_stages", ())]:
        for key in ("text_history", "changes"):
            for receipt in stage.get(key, ()):
                for field in ("before", "after"):
                    values = receipt.pop(field, None)
                    if values is not None:
                        receipt[field + "_sha256"] = [digest_text(v) for v in values]
    return row


def replay_texts(path, runs):
    """Only rehydrate from the original per-case prompt; the saved digest is authoritative."""
    if path is None:
        raise ValueError("Replaying this private trace requires its original --replay-prompts JSONL")
    supplied = {row["case_id"]: row for row in read_cases(path)}
    for row in runs:
        original = supplied.get(row["case_id"])
        if original is None or digest_text(original["prompt"]) != row["prompt_sha256"]:
            raise ValueError("Replay manifest has a missing case or a mismatched prompt digest")
        row["prompt"] = original["prompt"]


def protect_trial(trial, prompt_digests, plaintext_reasons=frozenset()):
    """Digest prompt-bearing trial fields.

    ``plaintext_reasons`` lists the tool's own fixed error messages. They are kept as
    written. Any other exception text can echo third-party or prompt-derived content,
    so it is replaced by a digest.
    """
    trial["prompt"] = "sha256:" + prompt_digests[trial["receiver_case"]]
    if trial.get("error_type") and trial.get("reason") and trial["reason"] not in plaintext_reasons:
        trial["error_detail_sha256"] = digest_text(trial["reason"])
        trial["reason"] = "Trial interrupted by " + trial["error_type"] + ". See the error detail digest."
    for arm in trial["arms"].values():
        if arm.get("review"):
            if arm.get("assessment_source") == arm["review"].get("source"):
                arm["assessment_source"] = "sha256:" + digest_text(arm["assessment_source"])
            arm["review"] = private_review(arm["review"])
        for event in arm.get("events", ()):
            if "detail" in event:
                event["detail_sha256"] = digest_text(str(event.pop("detail")))
