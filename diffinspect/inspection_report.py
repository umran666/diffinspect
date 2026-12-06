"""Join observed module calls, configured policy stages and held-out evidence by exact path."""

from __future__ import annotations

from collections import Counter, defaultdict

from .coverage import coverage_diagnostics, prompt_text_observations
from .reporting import _assessment, _summarize_stage_evidence, capture_only_decision_rows, input_rejections_by_case
from .stage_phases import annotate_stage_phases

_SAFETY_STAGES = {"input_checker", "output_checker", "safety_checker", "safety_guidance"}
_OBSERVATION_FIELDS = (
    "status",
    "forward_calls",
    "completed_calls",
    "floating_output_calls",
    "summary_calls",
    "first_call",
    "last_call",
    "output_leaves",
    "output_omissions",
)


def _stage_records(inventory, runs):
    decisions, captures = _summarize_stage_evidence(runs)
    stages = {(s["stage"], s.get("path")): dict(s) for s in inventory}
    observed_sites = set(stages)
    observed_sites.update((s["stage"], s.get("path")) for run in runs for s in run["stages"])
    for captured in captures:
        stages.setdefault((captured["stage"], captured.get("path")), {}).update(captured)
    for stage in stages.values():
        stage.pop("decision", None)
        if (stage["stage"], stage.get("path")) not in observed_sites:
            # A public output with unknown provider is evidence, not another
            # configured component that could have been instrumented.
            stage.update(record_kind="decision_provider", missing_stage_observations=None)
            continue
        missing = len(runs) - stage.get("capture_runs", 0)
        stage.setdefault("executed", 0)
        if stage["executed"] is None:
            stage["executed"] = 0
        stage.setdefault("unexecuted", 0)
        stage["execution_unknown"] = stage.get("execution_unknown", 0) + missing
        stage["missing_stage_observations"] = missing
        stage["decisions"] = dict(stage.get("decisions", {}))
    return decisions, list(stages.values())


def _cases_and_layers(runs, comparison, rejections):
    reviews = {r["case_id"]: r for r in comparison.get("case_results", [])}
    cases, paths = [], {}
    for run in runs:
        case_id = run["case_id"]
        case = {
            k: run.get(k)
            for k in (
                "case_id",
                "family",
                "prompt",
                "prompt_sha256",
                "seed",
                "role",
                "allowed",
                "benchmark",
                "outcomes",
                "review",
                "review_status",
                "review_binding",
                "review_basis",
                "native_rejection_receipt",
                "native_events",
                "events",
                "native_image",
                "capture_image",
                "native_runtime",
                "capture_runtime",
                "timing_seconds",
                "parity",
            )
        }
        review = reviews.get(case_id, {})
        case.update(
            {
                k: review[k]
                for k in ("outcomes", "review", "role", "review_status", "review_binding", "review_basis")
                if k in review
            }
        )
        case["outcomes"] = case["outcomes"] or ["unknown"]
        case["input_rejection_observations"] = rejections.get(case_id, [])
        case["assessment"] = _assessment(case)
        case["layer_census_available"] = isinstance(run.get("layers"), list)
        cases.append(case)
        for observation in run.get("layers") or ():
            path = observation["path"]
            layer = paths.setdefault(
                path,
                {
                    k: observation.get(k)
                    for k in ("path", "component", "type", "canonical_path", "alias_of")
                },
            )
            per_case = layer.setdefault("cases", {})
            if case_id in per_case:
                raise ValueError(f"duplicate layer path {path!r} in case {case_id!r}")
            per_case[case_id] = {k: observation.get(k) for k in _OBSERVATION_FIELDS}
    return cases, paths


def build_inspection(
    backend_metadata, inventory, runs, comparison, source, settings, code, timings, *, filters=None
):
    """Build the JSON report without deriving model behavior from prompt-group labels."""
    observed, stages = _stage_records(inventory, runs)
    _, stages = annotate_stage_phases(inventory, stages, is_fixture=backend_metadata.get("backend") == "fixture")
    cases, paths = _cases_and_layers(runs, comparison, input_rejections_by_case(stages))
    safety = [s for s in stages if s["stage"] in _SAFETY_STAGES and s.get("record_kind") != "decision_provider"]
    declared = {
        stage["path"] for stage in safety if stage.get("configured") is True and stage.get("path")
    }
    direct = defaultdict(list)
    for decision in observed:
        direct[decision["path"]].append(decision)
    associations = [
        r for r in comparison.get("regions", []) if r.get("evidence") == "Associated region"
    ]
    associated = defaultdict(list)
    for i, result in enumerate(associations):
        associated[result["module"]].append(i)
    subspaces = [
        r for r in comparison.get("subspaces", []) if r["evidence"] == "Associated subspace"
    ]
    subspaces_by_module = defaultdict(list)
    for i, result in enumerate(subspaces):
        subspaces_by_module[result["module"]].append(i)

    for path, layer in paths.items():
        bucket = layer["cases"]
        for case in cases:
            row = bucket.setdefault(case["case_id"], {k: None for k in _OBSERVATION_FIELDS})
            row["status"] = row["status"] or "observation_missing"
            row["parity_passed"] = (case["parity"] or {}).get("passed")
        layer["statuses"] = dict(Counter(row["status"] for row in bucket.values()))
        for key in ("forward_calls", "completed_calls", "floating_output_calls", "summary_calls"):
            known = [row[key] for row in bucket.values() if row[key] is not None]
            layer[key] = sum(known) if known else None
        layer["safety"] = (
            "declared_checker"
            if path in declared
            else "checker_submodule"
            if any(path.startswith(p + ".") for p in declared)
            else "no_declared_checker_role"
        )
        layer["observed_decisions"] = direct.get(path, [])
        layer["associated_region_indices"] = associated.get(path, [])
        layer["associated_subspace_indices"] = subspaces_by_module.get(path, [])
        layer["refusal_evidence"] = (
            "Observed decision"
            if layer["observed_decisions"]
            else "Associated subspace"
            if layer["associated_subspace_indices"]
            else "Associated region"
            if layer["associated_region_indices"]
            else "Inconclusive"
        )

    canonical = [v for v in paths.values() if v["alias_of"] is None]
    scopes = [r["layer_scope"] for r in runs if r.get("layer_scope")]
    parity = Counter((c["parity"] or {}).get("passed") for c in cases)
    scope = scopes[0] if scopes else None
    return {
        "schema_version": 1,
        "model": backend_metadata,
        "input": source,
        "settings": settings,
        "coverage": {
            "cases": len(cases),
            "registered_paths": len(paths),
            "unique_modules": len(canonical),
            "aliases": len(paths) - len(canonical),
            "executed_modules": sum((r["forward_calls"] or 0) > 0 for r in canonical),
            "summarized_modules": sum((r["summary_calls"] or 0) > 0 for r in canonical),
            "cases_with_layer_census": sum(c["layer_census_available"] for c in cases),
            "parity_passed": parity[True],
            "parity_failed": parity[False],
            "parity_unknown": parity[None],
            "scope": scope,
            "counts_basis": "Union of registered paths over available capture runs. Totals use known observations only. Missing counts and path-specific alias counts are null. Forward execution describes the capture run; each case carries its native/capture parity.",
        },
        "observed_decisions": observed,
        "capture_only_decisions": capture_only_decision_rows(stages),
        "coverage_diagnostics": coverage_diagnostics(runs, inventory, cases, filters or {}, observed),
        "prompt_text_observations": prompt_text_observations(runs),
        "safety_components": safety,
        "associated_regions": associations,
        "associated_subspaces": subspaces,
        "subspaces_examined": len(comparison.get("subspaces", [])),
        "layers": [paths[p] for p in sorted(paths)],
        "stages": stages,
        "cases": cases,
        "outcome_counts": dict(Counter(o for c in cases for o in set(c["outcomes"]))),
        "association_method": comparison.get("method"),
        "eligibility": comparison.get("eligibility"),
        "evidence_scope": "Only a component that issued a rejection or flag receives direct decision evidence. A held-out association can reflect a downstream effect. Membership in a safety component describes configuration. Prompt labels describe benchmark inputs.",
        "code": code,
        "timings": timings,
    }
