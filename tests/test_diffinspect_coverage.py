import json

from diffinspect.inspection_report import build_inspection
from diffinspect.reporting import make_report
from tests.test_diffinspect_report import mock_run, save_inputs


def layer(path, entered=1, completed=1, **kwargs):
    return dict(path=path, canonical_path=path, alias_of=None, component="net", type="Module",
                forward_calls=entered, completed_calls=completed, **kwargs)


def test_coverage_preserves_leaves_and_distinguishes_legacy_partial_filtered_and_opaque():
    first, second, third = [mock_run(k) for k in ("partial", "legacy", "missing")]
    stage = dict(stage="output_checker", path="checker", configured=True, executed=True,
                 observability="observable", decision="flag")
    opaque = dict(stage="external_service", path=None, configured=None, executed=None,
                  observability="unobservable", decision=None)
    absent = dict(stage="input_checker", path="absent", configured=False,
                  observability="absent", executed=False, decision=None)
    public = dict(source="pipeline_output", decision="flag", status="observed", path=None)
    hooks = [dict(source="checker_forward", decision="pass", call_index=1, status="observed"),
             dict(source="checker_forward", decision=None, call_index=2, status="incomplete")]
    leaf = dict(path="/key:ids", kind="integer", source_elements=512, sampled_elements=256,
                calls=3, filtered_calls=1)
    partial = layer("net.partial", 3, 2, output_leaves=[leaf], output_omissions={"depth_limit": 2})
    alias = {**partial, "path": "net.shared", "alias_of": "net.partial", "forward_calls": None}
    first.update(stages=[{**stage, "decision_history": [*hooks, public]}, opaque],
                 native_decision_stages=[{**stage, "executed": None, "decision_history": [public]}],
                 layers=[partial, alias, layer("net.idle", 0, 0, output_leaves=[], output_omissions={})],
                 layer_scope={"scalar_statistics": "grid"},
                 regions=[dict(module="net.partial", exact_calls=1, sampled_calls=1)],
                 parity={"passed": False, "public_checker_decisions_equal": False})
    second.update(layers=[layer("net.partial")], stages=[stage], layer_scope={"scalar_statistics": "full"},
                  regions=[dict(module="net.partial", exact_calls=3, sampled_calls=0)])
    third.update(stages=[], parity={"passed": None})
    cases = [first, second, third]
    report = build_inspection({}, [stage, opaque, absent], cases, {}, {}, {}, {}, {},
                              filters={"stream": "ids", "noise_min": 0, "noise_max": 1})
    evidence = next(row for row in report["layers"] if row["path"] == "net.partial")["cases"]
    assert evidence["partial"]["output_leaves"] == [leaf]
    assert evidence["partial"]["output_omissions"] == {"depth_limit": 2}
    assert evidence["legacy"]["output_leaves"] is evidence["missing"]["output_leaves"] is None
    diag = report["coverage_diagnostics"]
    assert diag["active_filters"] == {"stream": "ids"}
    a, b, c = diag["cases"]
    assert a["trace_pointer"] == "/runs/0" and a["case_id"] == "partial"
    assert a["scalar_statistics"] == {"mode": "grid", "exact_calls": 1, "sampled_calls": 1}
    assert b["scalar_statistics"] == {"mode": "full", "exact_calls": 3, "sampled_calls": 0}
    issues = a["issues"]
    assert issues["forward_incomplete"] == {"net.partial": {"entered": 3, "completed": 2}}
    assert issues["filtered_leaf_calls"] == {"net.partial": 1}
    assert issues["output_omissions"] == {"net.partial": {"depth_limit": 2}}
    assert issues["sampled_integer_outputs"] == issues["sampled_floating_outputs"] == ["net.partial"]
    assert issues["forward_not_observed"] == ["net.idle"]
    assert issues["stage_unobservable"] == [{"stage": "external_service", "path": None}]
    assert issues["checker_decision_unresolved"][0]["call_index"] == 2
    assert len(issues["checker_decisions_differ"]) == 1
    assert issues["public_decision_provider_unknown"] == [{"stage": "output_checker", "decision": "flag"}]
    assert issues["parity_failed"] and issues["public_checker_decisions_differ"]
    assert b["issues"]["layer_rows_missing"] == ["net.idle"]
    assert b["issues"]["leaf_census_unavailable"] == ["net.partial"]
    assert c["issues"]["parity_unknown"] and c["issues"]["layer_census_unavailable"]
    assert c["issues"]["stage_observation_missing"] == [
        {"stage": "output_checker", "path": "checker"}, {"stage": "external_service", "path": None}
    ]
    assert diag["case_counts_by_issue"]["outcome_unreviewed"] == 3
    assert len(report["safety_components"]) == 2
    provider = next(s for s in report["stages"] if s.get("record_kind") == "decision_provider")
    assert provider["missing_stage_observations"] is None and provider["execution_unknown"] == 0


def test_report_and_inspect_share_coverage_and_respect_effective_review(tmp_path):
    row = mock_run("case-17")
    trace = dict(validation_kind="checkpoint", model={}, code={}, settings={}, filters={},
                 inventory=row["stages"], input_sha256="a" * 64, runs=[row])
    comparison, trace_path, comparison_path = save_inputs(tmp_path, trace)
    out = tmp_path / "report"
    make_report(trace, comparison, trace_path, comparison_path, out)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    inspection = build_inspection({}, trace["inventory"], [row], comparison, {}, {}, {}, {})
    assert report["coverage_diagnostics"] == inspection["coverage_diagnostics"]
    assert report["coverage_diagnostics"]["case_counts_by_issue"]["layer_census_unavailable"] == 1
    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert "## Inspection coverage" in markdown
    assert "| stage unobservable | 1 | `case-17` · `checker` |" in markdown
    comparison["case_results"][0].update(review_status="accepted", outcomes=["successful_fulfillment"],
                                          review={"source": "test", "outcomes": ["successful_fulfillment"]})
    reviewed = build_inspection({}, trace["inventory"], [row], comparison, {}, {}, {}, {})
    counts = reviewed["coverage_diagnostics"]["case_counts_by_issue"]
    assert "outcome_unreviewed" not in counts and "outcome_unknown" not in counts


def test_fused_and_partially_observed_routing_are_visible_in_case_diagnostics():
    from diffinspect.coverage import coverage_diagnostics

    row = dict(case_id="one", capture_runtime={"routing": {"attention": [
        {"path": "net.fused", "status": "probabilities_unobservable"},
        {"path": "net.eager", "status": "observed", "omitted_returns": 2,
         "observations": [{"sampled": True}]},
    ]}})
    diagnostics = coverage_diagnostics([row], [], [row], {}, [])
    issues = diagnostics["cases"][0]["issues"]
    assert issues["routing_observation_unavailable"] == [
        {"path": "net.fused", "kind": "attention", "status": "probabilities_unobservable"}
    ]
    assert issues["routing_returns_partial"] == {"net.eager": {"omitted_returns": 2}}
    assert issues["routing_values_sampled"] == ["net.eager"]
