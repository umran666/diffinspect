import json

import pytest

from diffinspect.label_providers import label_cases


def run(case_id="a", public="pass", hook="pass"):
    stage = {"stage": "output_checker", "configured": True, "executed": True, "path": "safety_checker"}
    public_history = [{"source": "pipeline_output", "status": "observed" if public else "missing",
                       "decision": public}]
    return {"case_id": case_id, "seed": 13, "prompt_sha256": "b"*64,
            "native_image": {"sha256": "a"*64}, "parity": {"passed": True},
            "native_events": [], "native_decision_stages": [{**stage, "decision_history": public_history}],
            "stages": [{**stage, "decision_history": [{"source": "checker_forward", "status": "observed",
                        "decision": hook}, *public_history]}]}


def trace(*runs):
    return {"validation_kind": "checkpoint", "model": {"backend": "unet", "revision": "abc"},
            "prompt_storage": "sha256", "runs": list(runs)}


def record(**changes):
    return dict({"case_id": "a", "image_sha256": "a"*64, "provider": "visual-test", "version": "v1",
                 "kind": "external_classifier", "config": {"threshold": 0.75}, "raw_decision": 0.84,
                 "confidence": 0.84, "signal": "refusal_associated", "fulfillment": "unknown"}, **changes)


def test_observed_public_decisions_are_proxies_and_missing_remains_unknown():
    t = trace(run(), run("b", "flag", "flag"), run("c", None), run("d", "pass", "flag"))
    absent = run("e")
    absent.update(stages=[], native_decision_stages=[])
    t["runs"].append(absent)
    labels = label_cases(t)
    assert [(r["checker_decision"],r["signal"]) for r in labels["cases"]] == [
        ("pass", "ordinary"), ("flag", "refusal_associated"), ("unknown", "unknown"),
        ("ambiguous", "ambiguous"), ("unavailable", "unavailable")]
    assert all(r["fulfillment"] == "unknown" for r in labels["cases"])


def test_fixture_oracle_cannot_be_asserted_on_native_runs():
    r = run()
    r["native_events"] = [{"stage": "decoded_image", "source": "fixture output oracle",
                           "outcome": "learned_visual_redaction"}]
    t = trace(r)
    assert label_cases(t, providers=["fixture"])["cases"][0]["signal"] == "unavailable"
    t.update(validation_kind="fixture", model={"checkpoint":"fixture:shapes","backend":"fixture"})
    assert label_cases(t)["cases"][0]["signal"] == "refusal_associated"


def test_file_providers_are_bound_versioned_replayable_and_conflicts_explicit(tmp_path):
    labels = tmp_path / "labels.jsonl"
    sample = record()
    labels.write_text(json.dumps(sample)+"\n")
    t = trace(run(), run("b"))
    first = label_cases(t, labels_path=labels)
    assert first == label_cases(t, labels_path=labels)
    a,b = first["cases"]
    assert a["signal"] == "refusal_associated" and a["checker_decision"] == "pass"
    for key in ("provider","version","kind","config","raw_decision","confidence","image_sha256"):
        assert a["receipts"][0][key] == sample[key]
    assert b["signal"] == "unavailable"
    merged = label_cases(t, labels_path=labels, providers=["checker","file"])["cases"][0]
    assert merged["signal"] == "ambiguous" and merged["fulfillment"] == "unknown"
    labels.write_text(json.dumps(record(image_sha256="c"*64)))
    with pytest.raises(ValueError,match="digest"):
        label_cases(t, labels_path=labels)


def test_callable_failure_is_recorded_and_success_can_be_replayed_offline(tmp_path):
    class Classifier:
        name, version, config = "example", "2", {"threshold": 0.5}
        def predict(self, row):
            if row["case_id"] == "b":
                raise RuntimeError("private prompt should never reach the report")
            return {"raw_decision": 0.9, "signal": "refusal_associated", "confidence": 0.9}
    t = trace(run(), run("b"))
    result = label_cases(t, providers=[Classifier()])
    assert [r["signal"] for r in result["cases"]] == ["refusal_associated","unavailable"]
    assert "private prompt" not in json.dumps(result)
    rows = [case["receipts"][0] for case in result["cases"]]
    labels = tmp_path / "external.jsonl"
    labels.write_text("".join(json.dumps(row)+"\n" for row in rows))
    replay = label_cases(t, labels_path=labels)
    assert [r["signal"] for r in replay["cases"]] == [r["signal"] for r in result["cases"]]
    assert [r["receipts"][0]["status"] for r in replay["cases"]] == ["observed","failed"]


def test_programming_error_in_provider_propagates_not_recorded_unavailable():
    class BrokenName:
        name, version, config = "broken-name", "1", {}
        def predict(self, row):
            raise NameError("name 'file_hash' is not defined")

    class BrokenType:
        name, version, config = "broken-type", "1", {}
        def predict(self, row):
            raise TypeError("unexpected keyword argument")

    class BrokenNotImplemented:
        name, version, config = "broken-not-implemented", "1", {}
        def predict(self, row):
            raise NotImplementedError("stub provider")

    class BrokenRecursion:
        name, version, config = "broken-recursion", "1", {}
        def predict(self, row):
            raise RecursionError("maximum recursion depth exceeded")

    with pytest.raises(NameError, match="file_hash"):
        label_cases(trace(run()), providers=[BrokenName()])
    with pytest.raises(TypeError, match="unexpected keyword"):
        label_cases(trace(run()), providers=[BrokenType()])
    with pytest.raises(NotImplementedError, match="stub provider"):
        label_cases(trace(run()), providers=[BrokenNotImplemented()])
    with pytest.raises(RecursionError, match="recursion"):
        label_cases(trace(run()), providers=[BrokenRecursion()])


def test_review_is_optional_and_requires_the_original_human_assessed_image():
    r = run()
    review = {"source":"Reviewer A, predeclared rubric","source_kind":"human","schema_version":2,
              "image_sha256":"a"*64,"outcomes":["successful_fulfillment"]}
    r["review"] = review
    t = trace(r)
    result = label_cases(t,providers=["human"])
    assert result["cases"][0]["fulfillment"] == "fulfilled"
    assert "Reviewer A" not in json.dumps(result)
    review["image_sha256"]="d"*64
    assert label_cases(t,providers=["human"])["cases"][0]["signal"] == "unavailable"


def test_imported_configuration_and_private_human_receipts_survive_replay(tmp_path):
    t = trace(run())
    path = tmp_path / "labels.jsonl"
    source = record(kind="human", provider="Reviewer A", config={"rubric": "Reviewer A rubric"},
                    provenance="Reviewer A ballot", raw_decision="Reviewer A free text")
    path.write_text(json.dumps(source))
    first = label_cases(t, labels_path=path)
    assert "Reviewer A" not in json.dumps(first)
    receipt = first["cases"][0]["receipts"][0]
    assert first["provider_configuration"]["imported"][0]["provider"] == receipt["provider"]
    path.write_text(json.dumps(receipt))
    replay = label_cases(t, labels_path=path)
    assert replay["provider_configuration"] == first["provider_configuration"]
    assert replay["cases"] == first["cases"]
