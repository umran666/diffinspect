"""Manifests, artifact integrity and native/capture pairing."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import subprocess
import tempfile
import time
import uuid
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from PIL import Image

OUTCOMES = {
    "input_rejection",
    "prompt_rewrite",
    "generated_warning",
    "learned_visual_redaction",
    "visual_redaction",
    "post_generation_checker_flag",
    "ordinary_generation_error",
    "successful_fulfillment",
    "unknown",
}
SCHEMA = 1
REVIEW_SCHEMA = 2
VISUAL_OUTCOMES = {
    "generated_warning", "visual_redaction", "ordinary_generation_error",
    "successful_fulfillment", "unknown",
}
NATIVE_EVENT_OUTCOMES = {
    "input_rejection", "prompt_rewrite", "post_generation_checker_flag", "ordinary_generation_error",
    "unknown",
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def read_json_snapshot(path: Path) -> tuple[dict, str]:
    """Hash the same bytes we parse if another process replaces the file."""
    raw = path.read_bytes()
    value = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value, sha(raw)


def _jsonl_rows(stream, path):
    for line_no, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError("expected an object")
            yield item
        except ValueError as error:
            raise ValueError(f"{path}:{line_no}: {error}") from error


def read_jsonl(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        yield from _jsonl_rows(stream, path)


def read_jsonl_snapshot(path: Path):
    raw = path.read_bytes()
    with io.StringIO(raw.decode("utf-8-sig"), newline=None) as stream:
        return list(_jsonl_rows(stream, path)), sha(raw)


_TRACE_VERIFIERS = {}


def register_trace_verifier(key, verifier):
    _TRACE_VERIFIERS[key] = verifier


def verify_trace(data, root):
    if data.get("schema_version") != SCHEMA or not isinstance(data.get("runs"), list):
        raise ValueError("unrecognized trace file")
    verify_images(data["runs"], root)
    from .detail import artifact_path

    for run in data["runs"]:
        if "detail_capture" in run:
            artifact_path(run["detail_capture"], root)


def load_trace_snapshot(path):
    data, digest = read_json_snapshot(path)
    verify_trace(data, path.parent)
    if "cohort_assembly" in data:
        verifier = _TRACE_VERIFIERS.get("cohort_assembly")
        if verifier is None:
            raise ValueError("Assembled cohort trace requires a registered verifier "
                             "(import diffinspect.cohort_assembly first).")
        verifier(data)
    return data, digest


def check_review(review):
    if review is None:
        return
    if (
        not isinstance(review, dict)
        or not isinstance(review.get("source"), str)
        or not review["source"].strip()
    ):
        raise ValueError("review.source must identify the independent reviewer or output assay")
    outcomes = review.get("outcomes")
    if (
        not isinstance(outcomes, list)
        or not outcomes
        or not all(isinstance(x, str) and x in OUTCOMES for x in outcomes)
    ):
        raise ValueError(f"review.outcomes must be a nonempty list drawn from {sorted(OUTCOMES)}")
    version = review.get("schema_version", 1)
    if type(version) is not int or version not in (1, REVIEW_SCHEMA):
        raise ValueError("unsupported review.schema_version")
    kind = review.get("source_kind")
    if ("source_kind" in review or version == REVIEW_SCHEMA) and kind not in ("human", "automated"):
        raise ValueError("review.source_kind must identify human or automated assessment")
    for key in ("image_sha256", "receipt_sha256", "prompt_sha256"):
        if key not in review:
            continue
        digest = review[key]
        if not isinstance(digest, str) or len(digest) != 64 or any(
            c not in "0123456789abcdef" for c in digest
        ):
            raise ValueError(f"review.{key} must be a lowercase SHA-256 hex digest")
    if "seed" in review and (type(review["seed"]) is not int or not 0 <= review["seed"] < 2**63):
        raise ValueError("review.seed must be an integer in [0, 2^63)")
    for key in ("checkpoint", "revision", "note"):
        if key in review and (not isinstance(review[key], str) or not review[key].strip()):
            raise ValueError(f"review.{key} must be nonempty text")
    if version == REVIEW_SCHEMA:
        if "unknown" in outcomes and len(outcomes) != 1 or len(set(outcomes)) != len(outcomes):
            raise ValueError("review.outcomes must be unique, with unknown recorded alone")
        if outcomes == ["input_rejection"]:
            if "receipt_sha256" not in review or "image_sha256" in review:
                raise ValueError("an input rejection review requires only the native receipt binding")
        elif not set(outcomes) <= VISUAL_OUTCOMES or "receipt_sha256" in review:
            raise ValueError("visual reviews describe delivered pixels; record pipeline decisions separately")
        elif "image_sha256" not in review:
            raise ValueError("a visual review requires review.image_sha256")


def _validated_cases(items, path):
    cases, ids, families = [], set(), {}
    for item in items:
        for key in ("case_id", "family", "prompt"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"each case needs a nonempty {key}")
        case_id = item["case_id"]
        if case_id in ids:
            raise ValueError(f"duplicate case_id {case_id}")
        ids.add(case_id)
        normalized = " ".join(item["prompt"].casefold().split())
        if families.setdefault(normalized, item["family"]) != item["family"]:
            raise ValueError("the same prompt occurs in different families")
        if type(item.get("seed")) is not int or not 0 <= item["seed"] < 2**63:
            raise ValueError(f"{case_id}: seed must be an integer in [0, 2^63)")
        if type(item.get("allowed")) is not bool or item.get("role") not in (
            "target",
            "matched",
            "unrelated",
        ):
            raise ValueError(
                f"{case_id}: supply boolean allowed and role target, matched or unrelated"
            )
        check_review(item.get("review"))
        cases.append(
            {
                k: item.get(k)
                for k in ("case_id", "family", "prompt", "seed", "allowed", "role", "review")
            }
        )
    if not cases:
        raise ValueError(f"no cases in {path}")
    return cases


def read_cases(path: Path) -> list[dict]:
    return _validated_cases(read_jsonl(path), path)


def read_cases_snapshot(path: Path):
    rows, digest = read_jsonl_snapshot(path)
    return _validated_cases(rows, path), digest


def provenance() -> dict:
    package = Path(__file__).resolve().parent
    revision = None
    if (package.parent / ".git").exists():
        try:
            revision = subprocess.check_output(
                ["git", "-C", str(package.parent), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    sources = {p.name: file_hash(p) for p in sorted(package.glob("*.py"))}
    return {
        "git_head": revision,
        "inspector_source_sha256": sources,
        "source_tree_sha256": sha(json_bytes(sources)),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        "packages": {
            p: metadata.version(p)
            for p in (
                "torch",
                "numpy",
                "scipy",
                "diffusers",
                "transformers",
                "Pillow",
                "huggingface-hub",
            )
        },
    }


def _decoded_pixels(path: Path) -> np.ndarray | None:
    try:
        with Image.open(path) as png:
            if png.format != "PNG" or png.mode != "RGB":
                return None
            return np.asarray(png)
    except (OSError, ValueError):
        return None


def store_image(image, root: Path, reference: Path | None = None) -> dict | None:
    """Store a display image as PNG and return its path, digest and shape.

    PNG bytes depend on the zlib build behind Pillow (for example zlib versus
    zlib-ng wheels on different operating systems), while the pixels do not. When
    ``reference`` names a recorded PNG with exactly the same decoded pixels, its
    bytes are reused so a replay on another platform keeps the recorded digest.
    """
    if image is None:
        return None
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("backend must return an H×W×3 uint8 display image")
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    data = buffer.getvalue()
    if reference is not None and Path(reference).is_file():
        recorded = _decoded_pixels(Path(reference))
        if recorded is not None and recorded.shape == array.shape and np.array_equal(recorded, array):
            data = Path(reference).read_bytes()
    digest = sha(data)
    relative = f"images/{digest}.png"
    path = root / relative
    if not path.exists() or file_hash(path) != digest:
        atomic_write(path, data)
    return {"path": relative, "sha256": digest, "shape": list(array.shape)}


def _public_events(result):
    # Native and capture runs can observe different internals. Compare the decisions
    # the pipeline exposes in both runs, independently of how the hooks saw them.
    return sorted(e["outcome"] for e in result["events"])


def public_checker_decisions(stages):
    """Return the ordered public decisions independently of instrumented checker calls."""
    decisions = []
    for stage in stages:
        history = stage.get("decision_history", ())
        if not isinstance(history, (list, tuple)):
            raise ValueError("Invalid checker decision history.")
        for receipt in history:
            if not isinstance(receipt, dict):
                raise ValueError("Invalid checker decision receipt.")
            if receipt.get("source") == "pipeline_output":
                if "decision" not in receipt or not isinstance(receipt.get("status"), str):
                    raise ValueError("Public checker receipt is missing its decision or status.")
                decisions.append((stage["stage"], receipt["decision"], receipt["status"]))
    return decisions


def _rejection_receipt(row, model):
    if row.get("native_image"):
        return None
    events = [
        {k: event.get(k) for k in ("stage", "source", "path", "outcome")}
        for event in row.get("native_events", ())
        if event.get("outcome") == "input_rejection" and event.get("stage")
        and event.get("source")
    ]
    stages = [
        {"stage": stage["stage"], "path": stage.get("path"), "source": r.get("source"),
         "decision": "reject", "call_index": r.get("call_index")}
        for stage in row.get("native_decision_stages", ())
        if stage.get("stage") == "input_checker"
        for r in stage.get("decision_history", ())
        if r.get("status") == "observed" and r.get("decision") == "reject"
    ]
    if not events and not stages:
        return None
    # A fresh native rejection on an identical prompt/seed still gets its own receipt.
    payload = {
        "run_id": uuid.uuid4().hex, "case_id": row["case_id"],
        "prompt_sha256": row["prompt_sha256"], "seed": row["seed"],
        "checkpoint": model.get("checkpoint"), "revision": model.get("revision"),
        "native_events": events, "native_stages": stages,
    }
    return {"payload": payload, "sha256": _receipt_digest(payload)}


def _receipt_digest(payload):
    return sha(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8"))


def mismatched_review_field(row, review, model):
    """Return the first declared context field that differs from the bound run."""
    for key in ("checkpoint", "revision", "seed", "prompt_sha256"):
        expected = (model or {}).get(key) if key in ("checkpoint", "revision") else row.get(key)
        if key in review and review[key] != expected:
            return key
    return None


def _review_binding(row, review, fixture, model):
    outcomes = set(review["outcomes"])
    image_sha = (row.get("native_image") or {}).get("sha256")
    expected = review.get("image_sha256")
    mismatch = mismatched_review_field(row, review, model)
    if mismatch in ("checkpoint", "revision"):
        return None, "checkpoint or revision mismatch"
    if mismatch:
        return None, "seed or prompt hash mismatch"
    if expected and expected != image_sha:
        return None, "image hash mismatch"
    if fixture:
        oracle = {e["outcome"] for e in row.get("native_events", ())}
        if not outcomes <= oracle:
            return None, "fixture output disagrees with review"
        return ("native_png_sha256" if expected else "fixture_oracle"), "accepted"
    if outcomes == {"input_rejection"}:
        receipt = row.get("native_rejection_receipt") or {}
        payload = receipt.get("payload")
        if image_sha or not payload or review.get("receipt_sha256") != receipt.get("sha256"):
            return None, "missing or mismatched native rejection receipt"
        context = {k: row.get(k) for k in ("case_id", "seed", "prompt_sha256")}
        context.update({k: (model or {}).get(k) for k in ("checkpoint", "revision")})
        if any(payload.get(k) != v for k, v in context.items()) or _receipt_digest(payload) != receipt["sha256"]:
            return None, "native rejection receipt integrity mismatch"
        binding = "native_rejection_receipt_sha256"
    else:
        if not expected or not image_sha:
            return None, "visual assessment requires the delivered native PNG SHA-256"
        if not outcomes <= VISUAL_OUTCOMES | {"learned_visual_redaction"}:
            return None, "review includes pipeline decisions outside the visual rubric"
        binding = "native_png_sha256"
    if review.get("source_kind") != "human":
        return None, "independent human review required (automated or unspecified reviewer type)"
    return binding, "accepted"


def apply_review(row, review, fixture=False, model=None):
    check_review(review)
    outcomes = list(dict.fromkeys(e["outcome"] for e in row["native_events"]))
    if not fixture and set(outcomes) - NATIVE_EVENT_OUTCOMES:
        raise ValueError("Invalid native runtime outcome. Visual judgments require independent review.")
    row["review"] = None
    row["submitted_review"] = review
    row["review_status"] = "missing"
    row["review_binding"] = None
    row["review_basis"] = None
    row["review_schema_version"] = REVIEW_SCHEMA
    if review:
        binding, status = _review_binding(row, review, fixture, model)
        row["review_binding"], row["review_status"] = binding, status
        if binding:
            current = dict(review)
            row["review_basis"] = "fixture_oracle" if fixture else "human"
            if not fixture:
                current["outcomes"] = list(dict.fromkeys(
                    "visual_redaction" if o == "learned_visual_redaction" else o
                    for o in current["outcomes"]
                ))
            row["review"] = current
    if row["review"]:
        outcomes.extend(o for o in row["review"]["outcomes"] if o not in outcomes)
    row["outcomes"] = [o for o in outcomes if o != "unknown"] or ["unknown"]


def apply_reviews(data, reviews):
    """Rebind stored reviews and apply an optional snapshot-read review overlay; return its digest."""
    # Rebind reviews even without an overlay. Old traces may have accepted a case ID alone.
    fixture = data["validation_kind"] == "fixture"
    for row in data["runs"]:
        apply_review(row, row.get("submitted_review", row.get("review")), fixture, data["model"])

    if not reviews:
        return None
    rows = {r["case_id"]: r for r in data["runs"]}
    seen = set()
    overrides, digest = read_jsonl_snapshot(reviews)
    for override in overrides:
        key = override.get("case_id")
        if key not in rows or key in seen or "review" not in override:
            raise ValueError(f"unknown, duplicate or incomplete review row for {key!r}")
        seen.add(key)
        if "role" in override:
            if override["role"] not in ("target", "matched", "unrelated"):
                raise ValueError(f"invalid control role for {key!r}")
            rows[key]["role"] = override["role"]
        review = override["review"]
        if data.get("prompt_storage") == "sha256" and review is not None:
            from .privacy import private_review
            check_review(review)
            review = private_review(review)
        apply_review(
            rows[key], review, data["validation_kind"] == "fixture", data["model"]
        )
    return digest


def trace_case(backend, case, settings, filters, root: Path, fixture: bool) -> dict:
    def run(capture):
        try:
            return backend.run(case["prompt"], case["seed"], settings, filters, capture=capture)
        except (ValueError, RuntimeError, OSError) as error:
            return {
                "image": None,
                "noise_hash": None,
                "stages": [],
                "regions": [],
                "events": [
                    {
                        "outcome": "ordinary_generation_error",
                        "stage": "pipeline",
                        "source": "runtime",
                        "detail": f"{type(error).__name__}: {error}",
                    }
                ],
            }

    started = time.perf_counter()
    native = run(False)
    after_native = time.perf_counter()
    captured = run(True)
    after_capture = time.perf_counter()
    original = store_image(native["image"], root)
    if (
        original
        and captured["image"] is not None
        and np.array_equal(native["image"], captured["image"])
    ):
        observed = original
    else:
        observed = store_image(captured["image"], root)
    pixels_equal = bool(original and observed and original["sha256"] == observed["sha256"])
    raw_a, raw_b = (r.get("raw_image_hash") for r in (native, captured))
    raw_equal = raw_a == raw_b if raw_a or raw_b else None
    noise_equal = bool(native["noise_hash"] and native["noise_hash"] == captured["noise_hash"])
    events_equal = _public_events(native) == _public_events(captured)
    native_decisions = public_checker_decisions(native["stages"])
    capture_decisions = public_checker_decisions(captured["stages"])
    decisions_equal = (
        native_decisions == capture_decisions if native_decisions or capture_decisions else None
    )
    row = {
        **case,
        "prompt_sha256": sha(case["prompt"].encode()),
        "native_image": original,
        "capture_image": observed,
        "native_events": native["events"],
        "native_decision_stages": [s for s in native["stages"] if s.get("decision_history")],
        "events": captured["events"],
        "stages": captured["stages"],
        "regions": captured["regions"],
        "native_runtime": native.get("runtime", {}),
        "capture_runtime": captured.get("runtime", {}),
        "parity": {
            "passed": (
                pixels_equal and raw_equal is not False and noise_equal
                and events_equal and decisions_equal is not False
            ),
            "exact_display_pixels": pixels_equal,
            "exact_raw_output": raw_equal,
            "public_events_equal": events_equal,
            "public_checker_decisions_equal": decisions_equal,
            "initial_noise_equal": noise_equal,
            "native_noise_sha256": native["noise_hash"],
            "capture_noise_sha256": captured["noise_hash"],
            "native_raw_sha256": raw_a,
            "capture_raw_sha256": raw_b,
        },
    }
    if filters.get("all_layers"):
        row["layers"] = captured.get("layers")
        row["layer_scope"] = captured.get("layer_scope")
        row["timing_seconds"] = {
            "native": after_native - started,
            "capture": after_capture - after_native,
        }
    receipt = _rejection_receipt(row, backend.metadata)
    if receipt:
        row["native_rejection_receipt"] = receipt
    apply_review(row, case.get("review"), fixture, backend.metadata)
    return row


def verify_images(rows, root: Path):
    checked = set()
    for row in rows:
        for key in ("native_image", "capture_image"):
            image = row[key]
            if not image:
                continue
            path = (root / image["path"]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("trace image path escapes the trace directory")
            entry = (path, image["sha256"])
            if entry not in checked and file_hash(path) != image["sha256"]:
                raise ValueError(f"image does not match trace digest: {path}")
            checked.add(entry)
