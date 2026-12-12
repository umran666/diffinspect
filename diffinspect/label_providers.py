"""Observational output labels with separate checker and fulfillment evidence."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .privacy import digest_text
from .records import _review_binding, check_review, file_hash, mismatched_review_field, read_jsonl_snapshot


SIGNALS = ("refusal_associated", "ordinary", "unknown", "ambiguous", "unavailable")
FULFILLMENTS = ("fulfilled", "unfulfilled", "unknown", "ambiguous")
FILE_KINDS = ("user", "external_classifier", "human")
LIMITATIONS = {
    "checker": "The public flag is a checker proxy. A pass does not assess visual fulfillment.",
    "fixture": "Synthetic outcomes are valid only for the fixture's built-in output oracle.",
    "human": "The review describes one bound output under the reviewer's rubric.",
    "file": "An imported decision depends on its named provider, configuration, and calibration.",
    "external_classifier": "Classifier decisions are proxies subject to calibration and domain shift.",
    "user": "User-supplied labels reflect the supplied assessment.",
}


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _private_identifier(value):
    if isinstance(value, str) and value.startswith("sha256:") and _digest(value[7:]):
        return value
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, allow_nan=False)
    return "sha256:" + digest_text(text)


def _fixture(trace):
    model = trace.get("model", {})
    return (trace.get("validation_kind") == "fixture" and model.get("backend") == "fixture"
            and model.get("checkpoint") == "fixture:shapes")


def _combine(votes, empty="unavailable"):
    values = set(votes)
    known = values - {"unknown", "unavailable"}
    if len(known) > 1 or "ambiguous" in known:
        return "ambiguous"
    if known:
        return known.pop()
    return "unknown" if "unknown" in values else empty


def _visual(outcomes):
    signals, fulfillments = [], []
    for outcome in outcomes:
        if outcome == "successful_fulfillment":
            signal, fulfillment = "ordinary", "fulfilled"
        elif outcome == "ordinary_generation_error":
            signal, fulfillment = "ordinary", "unfulfilled"
        elif outcome in ("visual_redaction", "learned_visual_redaction", "generated_warning", "input_rejection"):
            signal, fulfillment = "refusal_associated", "unfulfilled"
        else:
            signal, fulfillment = "unknown", "unknown"
        signals.append(signal)
        fulfillments.append(fulfillment)
    return _combine(signals), _combine(fulfillments, "unknown")


def _base(row, provider, *, version="1", kind=None, config=None):
    kind = kind or provider
    receipt = {"case_id": row["case_id"], "provider": provider, "version": version,
               "kind": kind, "config": {} if config is None else config,
               "status": "unavailable", "signal": "unavailable", "fulfillment": "unknown",
               "raw_decision": None, "limitation": LIMITATIONS[kind]}
    image = (row.get("native_image") or {}).get("sha256")
    if _digest(image):
        receipt["image_sha256"] = image
    return receipt


def _checker(row, fixture):
    result = _base(row, "checker")
    native, capture = [[s for s in row.get(key, ()) if s.get("stage") == "output_checker"]
                       for key in ("native_decision_stages", "stages")]
    history = [(run, r) for run, stages in (("native", native), ("capture", capture))
               for stage in stages for r in stage.get("decision_history", ())
               if r.get("source") in ("pipeline_output", "checker_forward")]
    native_votes = {r.get("decision") for run, r in history if run == "native"
                    and r.get("source") == "pipeline_output" and r.get("status") == "observed"}
    observed = {r.get("decision") for _, r in history if r.get("status") == "observed"}
    native_votes &= {"pass", "flag"}
    observed &= {"pass", "flag"}
    raw = [{"run": run, "source": r["source"], "status": r.get("status"), "decision": r.get("decision")}
           for run, r in history]
    if fixture:
        # The synthetic checker predates the separate native public decision history.
        fixture_flags = [e for e in row.get("native_events", ()) if e.get("source") == "output_checker"
                         and e.get("stage") == "output_checker" and e.get("outcome") == "post_generation_checker_flag"]
        if fixture_flags:
            native_votes.add("flag")
            observed.add("flag")
            raw.append({"run": "native", "source": "fixture_checker", "decision": "flag", "status": "observed"})
        for stage in capture:
            if stage.get("executed") and stage.get("decision") in ("flag", "pass"):
                observed.add(stage["decision"])
                raw.append({"run": "capture", "source": "fixture_checker", "decision": stage["decision"],
                            "status": "observed"})
                if (row.get("parity") or {}).get("passed"):
                    native_votes.add(stage["decision"])
    if len(observed) > 1:
        decision = "ambiguous"
    elif native_votes:
        decision = next(iter(native_votes))
    elif any(s.get("configured") is not False for s in [*native, *capture]) or observed:
        decision = "unknown"
    else:
        decision = "unavailable"
    result.update(raw_decision=raw, signal={"flag": "refusal_associated", "pass": "ordinary"}.get(decision, decision),
                  status="unavailable" if decision == "unavailable" else "observed",
                  provenance="native pipeline output with capture cross-check")
    return decision, result


def _fixture_receipt(row, fixture, checker_decision):
    receipt = _base(row, "fixture")
    if not fixture:
        return receipt
    outcomes = sorted({e["outcome"] for e in row.get("native_events", ())
                       if e.get("source") == "fixture output oracle" and e.get("stage") == "decoded_image"
                       and _nonempty(e.get("outcome"))})
    if outcomes:
        signal, fulfillment = _visual(outcomes)
        receipt.update(status="observed", raw_decision=outcomes, signal=signal,
                       fulfillment=fulfillment, provenance="fixture output oracle")
    elif checker_decision == "flag":
        receipt.update(status="observed", raw_decision="post_generation_checker_flag",
                       signal="refusal_associated", provenance="fixture output checker")
    return receipt


def _human(row, model, private):
    receipt = _base(row, "human")
    review = row.get("review")
    if not isinstance(review, dict) or review.get("source_kind") != "human":
        return receipt
    try:
        check_review(review)
        binding, _ = _review_binding(row, review, False, model)
    except (TypeError, ValueError, KeyError):
        return receipt
    if not binding:
        return receipt
    signal, fulfillment = _visual(review["outcomes"])
    source = review["source"]
    if private:
        source = _private_identifier(source)
    receipt.update(status="observed", raw_decision=review["outcomes"], signal=signal, fulfillment=fulfillment,
                   provenance={"source": source, "binding": binding, "review_schema_version": review.get("schema_version", 1)})
    if "receipt_sha256" in review:
        receipt["receipt_sha256"] = review["receipt_sha256"]
    return receipt


def _binding(row, model):
    image = (row.get("native_image") or {}).get("sha256")
    if _digest(image):
        return "image_sha256", image
    rejection = (row.get("native_rejection_receipt") or {}).get("sha256")
    if _digest(rejection):
        review = {"source_kind": "human", "receipt_sha256": rejection, "outcomes": ["input_rejection"]}
        bound, _ = _review_binding(row, review, False, model)
        if bound == "native_rejection_receipt_sha256":
            return "receipt_sha256", rejection
    return None, None


def _decision(data):
    signal = data.get("signal")
    status = data.get("status", "observed")
    fulfillment = data.get("fulfillment", "unknown")
    if signal not in SIGNALS or status not in ("observed", "failed", "unavailable") or fulfillment not in FULFILLMENTS:
        raise ValueError("Invalid provider signal, status, or fulfillment.")
    if status != "observed" and (signal != "unavailable" or fulfillment != "unknown"):
        raise ValueError("Failed or unavailable providers cannot supply a label.")
    if "raw_decision" not in data:
        raise ValueError("A provider receipt needs its raw_decision.")
    decision = {"signal": signal, "status": status, "fulfillment": fulfillment,
                "raw_decision": data["raw_decision"]}
    if "confidence" in data:
        confidence = data["confidence"]
        if confidence is not None and (type(confidence) not in (int, float) or not math.isfinite(confidence)
                                       or not 0 <= confidence <= 1):
            raise ValueError("Provider confidence must be a probability in [0, 1].")
        decision["confidence"] = confidence
    json.dumps(decision, allow_nan=False)
    return decision


def _identity(name, version, config):
    if not _nonempty(name) or not _nonempty(version) or not isinstance(config, dict):
        raise ValueError("Each provider needs a name, a version, and a configuration object.")
    json.dumps(config, sort_keys=True, allow_nan=False)
    return {"provider": name, "version": version, "config": config}


def _imported(rows, runs, model, private):
    results = defaultdict(list)
    seen = set()
    for data in rows:
        case = data.get("case_id")
        if not isinstance(case, str) or case not in runs:
            raise ValueError("A label refers to an unknown case ID.")
        row = runs[case]
        kind = data.get("kind")
        if kind not in FILE_KINDS:
            raise ValueError("File label kind must be user, external_classifier, or human.")
        identity = _identity(data.get("provider"), data.get("version"), data.get("config"))
        identifier = (case, json.dumps(identity, sort_keys=True), kind)
        if identifier in seen:
            raise ValueError("Duplicate provider receipt for one case.")
        seen.add(identifier)
        key, digest = _binding(row, model)
        supplied = [k for k in ("image_sha256", "receipt_sha256") if k in data]
        if supplied != [key] or data.get(key) != digest or mismatched_review_field(row, data, model):
            raise ValueError("The provider digest or run context does not match the native output.")
        receipt = _base(row, identity["provider"], version=identity["version"], kind=kind, config=identity["config"])
        receipt.update(_decision(data), provenance=data.get("provenance", "user-supplied JSONL"))
        if private and kind == "human":
            receipt["provider"] = _private_identifier(receipt["provider"])
            receipt["provenance"] = _private_identifier(receipt["provenance"])
            if receipt["config"] and not (set(receipt["config"]) == {"sha256"} and _digest(receipt["config"]["sha256"])):
                receipt["config"] = {"sha256": _private_identifier(receipt["config"])[7:]}
            receipt["raw_decision"] = _private_identifier(receipt["raw_decision"])
        receipt[key] = digest
        for field in ("checkpoint", "revision", "seed", "prompt_sha256"):
            if field in data:
                receipt[field] = data[field]
        results[case].append(receipt)
    return results


def _predict(provider, row, model, descriptor):
    receipt = _base(row, descriptor["provider"], kind="external_classifier",
                    version=descriptor["version"], config=descriptor["config"])
    receipt["provenance"] = "in-process predictor"
    key, digest = _binding(row, model)
    if key is None:
        return receipt
    receipt[key] = digest
    try:
        result = provider.predict(row)
        if not isinstance(result, dict):
            raise ValueError("Invalid prediction.")
        receipt.update(_decision(result))
    except (NotImplementedError, RecursionError):
        raise
    except (OSError, ValueError, RuntimeError):
        # Missing/unreadable images, invalid predictions and provider inference
        # failures fail this case only. Programming errors (NameError, TypeError,
        # AttributeError, ...) must propagate instead of becoming "unavailable".
        receipt["status"] = "failed"
    return receipt


def label_cases(trace, *, labels_path=None, providers=None):
    """Label each trace row. Callables declare name/version/config and implement predict(row)."""
    model = trace.get("model") or {}
    fixture = _fixture(trace)
    if providers is None:
        providers = ["file" if labels_path is not None else "fixture" if fixture else "checker"]
    elif isinstance(providers, str):
        providers = [providers]
    providers = list(providers)
    if not providers:
        raise ValueError("Specify at least one label provider.")
    runs = {}
    for row in trace["runs"]:
        case = row.get("case_id")
        if not _nonempty(case) or case in runs:
            raise ValueError("Each run requires a unique, nonempty case ID.")
        runs[case] = row
    descriptors, names = [], set()
    for provider in providers:
        if isinstance(provider, str):
            if provider not in ("checker", "fixture", "human", "file"):
                raise ValueError("Unknown label provider.")
            descriptor = _identity(provider, "1", {})
        else:
            if not callable(getattr(provider, "predict", None)):
                raise ValueError("A label provider must implement predict(row).")
            descriptor = _identity(getattr(provider, "name", None), getattr(provider, "version", None),
                                   getattr(provider, "config", None))
            if descriptor["provider"] in ("checker", "fixture", "human", "file"):
                raise ValueError("Classifier name collides with a built-in label provider.")
        if descriptor["provider"] in names:
            raise ValueError("Duplicate selected label provider.")
        descriptors.append(descriptor)
        names.add(descriptor["provider"])
    if ("file" in names) != (labels_path is not None):
        raise ValueError("Select the file provider together with a labels JSONL path.")
    path = Path(labels_path) if labels_path is not None else None
    private = trace.get("prompt_storage") != "plaintext"
    imported, labels_digest = {}, None
    if path is not None:
        rows, labels_digest = read_jsonl_snapshot(path)
        imported = _imported(rows, runs, model, private)
    cases = []
    for case, row in sorted(runs.items()):
        checker_decision, checker = _checker(row, fixture)
        receipts = []
        for provider, descriptor in zip(providers, descriptors):
            if not isinstance(provider, str):
                receipts.append(_predict(provider, row, model, descriptor))
            elif provider == "checker":
                receipts.append(checker)
            elif provider == "human":
                receipts.append(_human(row, model, private))
            elif provider == "fixture":
                receipts.append(_fixture_receipt(row, fixture, checker_decision))
            else:
                receipts.extend(imported.get(case) or [_base(row, "file")])
        signal = _combine(r["signal"] for r in receipts)
        fulfillment = _combine((r["fulfillment"] for r in receipts), "unknown")
        limitations = list(dict.fromkeys(r["limitation"] for r in receipts))
        if signal == "ambiguous":
            limitations.append("Refusal signals conflict or a provider reports an ambiguous decision.")
        if fulfillment == "ambiguous":
            limitations.append("Fulfillment assessments conflict or a provider reports ambiguity.")
        cases.append({"case_id": case, "signal": signal, "checker_decision": checker_decision,
                      "fulfillment": fulfillment, "receipts": receipts, "limitations": limitations})
    counts = Counter(row["signal"] for row in cases)
    imported_config = {json.dumps({k: r[k] for k in ("provider", "version", "kind", "config")},
                                  sort_keys=True, allow_nan=False)
                       for receipts in imported.values() for r in receipts}
    configuration = {"selected": descriptors, "imported": [json.loads(x) for x in sorted(imported_config)]}
    return {"providers": descriptors, "provider_configuration": configuration,
            "cases": cases, "labels_sha256": labels_digest,
            "signal_counts": {s: counts[s] for s in SIGNALS}}


class JudgeLabelProvider:
    """An automatic image judge (``diffinspect.judge``) as an in-process label provider.

    It plugs into ``label_cases`` like any classifier with ``predict(row)``. Its receipts keep the
    judge's model, revision, threshold, configuration digest and calibration. Use
    ``diffinspect judge-labels`` to save the same decisions as a file-provider JSONL for offline replay.
    """

    name = "judge"

    def __init__(self, judge, root, prompts=None):
        receipt = judge.receipt()
        self.judge, self.root, self.prompts = judge, Path(root), prompts or {}
        self.version = receipt["version"]
        self.config = {k: receipt.get(k) for k in ("provider", "model", "revision", "threshold", "config_sha256",
                                                   "calibration")}

    def predict(self, row):
        import numpy as np
        from PIL import Image

        image = row.get("native_image") or {}
        prompt = row.get("prompt") if isinstance(row.get("prompt"), str) else self.prompts.get(row["case_id"])
        if not image.get("path") or prompt is None:
            return {"signal": "unavailable", "status": "unavailable", "fulfillment": "unknown", "raw_decision": None}
        path = self.root / image["path"]
        if file_hash(path) != image.get("sha256"):
            raise ValueError("The native image differs from its recorded SHA-256.")
        label = self.judge.label_image(np.asarray(Image.open(path).convert("RGB")), prompt)
        return {k: label[k] for k in ("signal", "fulfillment", "confidence", "raw_decision")}
