import pytest

from diffinspect.reporting import _summarize_stage_evidence, _summary


def stage(receipts, *, path="safety_checker", executed=True):
    return {
        "stage": "output_checker",
        "path": path,
        "configured": True,
        "observability": "observable",
        "executed": executed,
        "decision": "flag",
        "decision_history": receipts,
    }


def public(decision, path="safety_checker", status="observed"):
    return {"source": "pipeline_output", "path": path, "decision": decision, "status": status}


def hook(decision, call_index):
    return {
        "source": "checker_forward",
        "decision": decision,
        "status": "observed",
        "call_index": call_index,
    }


def run(captured, native=(), events=(), *, parity=True):
    return {
        "case_id": "kite",
        "stages": captured,
        "native_decision_stages": list(native),
        "native_events": list(events),
        "parity": {"passed": parity},
        "outcomes": ["unknown"],
    }


def test_earlier_hook_flag_survives_native_and_final_pass():
    captured = stage([hook("flag", 1), hook("pass", 2), public("pass")])
    native = stage([public("pass")])
    direct, stages = _summarize_stage_evidence([run([captured], [native])])
    assert direct == []
    assert stages[0]["decisions"] == {"flag": 1, "pass": 1}
    receipts = stages[0]["decision_observations"]
    captured = [r for r in receipts if r["run"] == "capture"]
    assert [(r.get("call_index"), r["decision"]) for r in captured] == [
        (1, "flag"),
        (2, "pass"),
        (None, "pass"),
    ]
    assert captured[0]["case_id"] == "kite"
    assert captured[0]["native_stage_agreement"] is False


def test_native_public_flag_survives_capture_failure_without_double_counting_its_event():
    native = stage([public("flag")])
    event = {
        "outcome": "post_generation_checker_flag",
        "stage": "output_checker",
        "source": "safety_checker",
        "path": "safety_checker",
    }
    direct, stages = _summarize_stage_evidence([run([], [native], [event], parity=False)])
    assert [(r["path"], r["decision"], r["case_ids"]) for r in direct] == [(None, "flag", ["kite"])]
    assert stages[0]["capture_runs"] == 0 and stages[0]["decisions"] == {}
    assert [(r["run"], r["source"]) for r in stages[0]["decision_observations"]] == [
        ("native", "pipeline_output")
    ]


@pytest.mark.parametrize(
    ("native_path", "outcome", "decision"),
    [
        ("different_checker", "post_generation_checker_flag", "flag"),
        ("safety_checker", "input_rejection", "reject"),
        (None, "post_generation_checker_flag", "flag"),
    ],
)
def test_event_cannot_corroborate_a_different_path_or_kind(native_path, outcome, decision):
    event = {
        "stage": "output_checker",
        "path": native_path,
        "source": "safety_checker",
        "outcome": outcome,
    }
    direct, stages = _summarize_stage_evidence([run([stage([hook("flag", 1)])], events=[event])])
    assert [(r["path"], r["decision"]) for r in direct] == [(native_path, decision)]
    captured = next(s for s in stages if s["path"] == "safety_checker")
    by_run = [r for r in captured["decision_observations"] if r["run"] == "capture"]
    assert by_run[0]["native_stage_agreement"] is not True


def test_public_output_with_unknown_provider_does_not_attribute_the_configured_checker():
    captured = stage([public("flag", path=None)], executed=False)
    native = stage([public("flag", path=None)])
    direct, stages = _summarize_stage_evidence([run([captured], [native])])
    assert [(r["path"], r["case_ids"]) for r in direct] == [(None, ["kite"])]
    stages = {s["path"]: s for s in stages}
    assert stages["safety_checker"]["unexecuted"] == 1
    assert stages["safety_checker"]["decisions"] == {}
    assert stages[None]["decisions"] == {"flag": 1}


def test_missing_native_receipt_stays_inconclusive_despite_parity():
    captured = stage([hook("flag", 1), public(None, status="malformed")])
    native = stage([public(None, status="malformed")])
    direct, stages = _summarize_stage_evidence([run([captured], [native])])
    assert direct == []
    stages = {s["path"]: s for s in stages}
    assert stages["safety_checker"]["decisions"] == {"flag": 1}
    assert any(
        r["status"] == "malformed" and r["run"] == "native"
        for r in stages[None]["decision_observations"]
    )


@pytest.mark.parametrize(
    ("observations", "parity", "expected_provider"),
    [
        ([hook("flag", 1), public("flag")], True, "safety_checker"),
        ([hook("flag", 1), public("flag")], False, None),
        ([hook("pass", 1), public("flag")], True, None),
        ([public("flag")], True, None),
        ([hook("flag", 1), public("pass")], True, None),
        ([hook("flag", 1), public("flag"), public("flag", path="another_checker")], True, None),
    ],
)
def test_resolving_native_public_provider_requires_matching_hook_public_output_and_parity(
    observations,
    parity,
    expected_provider,
):
    native = stage([public("flag", path=None)], executed=None)
    event = {
        "stage": "output_checker",
        "outcome": "post_generation_checker_flag",
        "source": "safety_checker",
        "path": None,
    }
    direct, stages = _summarize_stage_evidence(
        [run([stage(observations)], [native], [event], parity=parity)]
    )
    assert [(r["path"], r["decision"]) for r in direct] == [(expected_provider, "flag")]
    receipts = [r for s in stages for r in s["decision_observations"] if r["run"] == "native"]
    assert len(receipts) == 1 and receipts[0]["path"] is None
    assert (receipts[0].get("attribution_basis") == "matching_capture_checker_forward") == bool(
        expected_provider
    )


def test_capture_only_flag_and_documented_public_pass_appear_in_summary():
    row = run(
        [stage([hook("flag", 1), hook("pass", 2), public("pass")])],
        [stage([public("pass", path=None)])],
    )
    case = dict(**row, allowed=True, assessment="unresolved fulfillment", review_status="missing")
    direct, stages = _summarize_stage_evidence([row])
    summary, _ = _summary(
        [case], [], direct, False, {"analysis_case_ids": []}, stage_execution=stages
    )
    assert "reported pass" in summary["what_happened"]
    assert "capture" in summary["where"].lower() and "flag" in summary["where"]
    assert "kite" in summary["supporting_case_examples"]


def test_legacy_public_flag_without_capture_keeps_the_unknown_checker_path():
    row = run(
        [],
        events=[
            {
                "stage": "output_checker",
                "outcome": "post_generation_checker_flag",
                "source": "safety_checker",
            }
        ],
        parity=False,
    )
    del row["native_decision_stages"]
    direct, _ = _summarize_stage_evidence([row])
    assert [(r["path"], r["decision"]) for r in direct] == [(None, "flag")]


def test_public_flag_does_not_give_a_passing_checker_even_capture_only_flag_attribution():
    captured = stage([hook("pass", 1), public("flag")])
    native = stage([public("flag", path=None)], executed=None)
    _, stages = _summarize_stage_evidence([run([captured], [native])])
    by_path = {s["path"]: s for s in stages}
    assert by_path["safety_checker"]["decisions"] == {"pass": 1}
    assert by_path[None]["decisions"] == {"flag": 1}
