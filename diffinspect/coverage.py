"""Per-case coverage from saved observations in a native/capture pair."""

from collections import Counter, defaultdict


def prompt_text_observations(runs):
    observations = []
    for run in runs:
        for stage in run.get("stages", ()):
            if stage["stage"] not in {"prompt_preprocessing", "prompt_rewriter"}:
                continue
            history = stage.get("text_history")
            if history is None:
                # Earlier PixArt captures saved changed texts only, without call indices.
                source = "text_normalization" if stage["stage"] == "prompt_preprocessing" else "rewriter_forward"
                history = [{**change, "source": source, "status": "changed",
                            "policy_rewrite_declared": None} for change in stage.get("changes", ())]
            for receipt in history:
                observations.append({**receipt, "case_id": run["case_id"], "run": "capture",
                                     "stage": stage["stage"], "path": stage.get("path")})
    return observations


def _layer_coverage(run, expected_paths, issues):
    layers = run.get("layers")
    if not isinstance(layers, list):
        issues["layer_census_unavailable"] = True
        return
    observed = {row["path"] for row in layers}
    missing = sorted(expected_paths - observed)
    if missing:
        issues["layer_rows_missing"] = missing
    for layer in layers:
        if layer.get("alias_of") is not None:
            continue
        path = layer["path"]
        entered, returned = layer.get("forward_calls"), layer.get("completed_calls")
        if entered == 0:
            issues.setdefault("forward_not_observed", []).append(path)
            continue
        if entered is None or returned is None:
            issues.setdefault("forward_counts_unknown", []).append(path)
        elif returned < entered:
            issues.setdefault("forward_incomplete", {})[path] = {"entered": entered, "completed": returned}
        leaves, omissions = layer.get("output_leaves"), layer.get("output_omissions")
        if not isinstance(leaves, list) or not isinstance(omissions, dict):
            issues.setdefault("leaf_census_unavailable", []).append(path)
        if omissions:
            issues.setdefault("output_omissions", {})[path] = omissions
        if isinstance(leaves, list):
            filtered = sum(leaf.get("filtered_calls", 0) for leaf in leaves)
            if filtered:
                issues.setdefault("filtered_leaf_calls", {})[path] = filtered
            if any(leaf.get("kind") == "integer" and
                   leaf.get("sampled_elements", 0) < leaf.get("source_elements", 0)
                   for leaf in leaves):
                issues.setdefault("sampled_integer_outputs", []).append(path)


def _scalar_coverage(run, issues):
    scope = run.get("layer_scope") or {}
    method = scope.get("scalar_statistics")
    if method is None and scope.get("max_elements_per_call"):
        method = "grid"
    counts = Counter()
    sampled, unavailable, nonfinite = set(), set(), set()
    for region in run.get("regions", ()):
        path = region["module"]
        exact, bounded = region.get("exact_calls"), region.get("sampled_calls")
        if exact is None or bounded is None:
            unavailable.add(path)
            counts["regions_without_call_counts"] += 1
        else:
            counts["exact_calls"] += exact
            counts["sampled_calls"] += bounded
            if bounded:
                sampled.add(path)
        if region.get("nonfinite_calls"):
            nonfinite.add(path)
    if sampled:
        issues["sampled_floating_outputs"] = sorted(sampled)
    if unavailable:
        issues["scalar_sampling_counts_unavailable"] = sorted(unavailable)
    if nonfinite:
        issues["nonfinite_scalar_outputs"] = sorted(nonfinite)
    return {"mode": method, **counts}


def _routing_coverage(run, issues):
    routing = (run.get("capture_runtime") or {}).get("routing") or {}
    for field in ("attention", "routers"):
        for row in routing.get(field, ()):
            status = row.get("status")
            if status and status != "observed":
                issues.setdefault("routing_observation_unavailable", []).append(
                    {"path": row["path"], "kind": field, "status": status}
                )
            partial = {k: row[k] for k in ("filtered_returns", "omitted_returns", "unsupported_returns")
                       if row.get(k)}
            if partial:
                issues.setdefault("routing_returns_partial", {})[row["path"]] = partial
            for observation in row.get("observations", ()):
                if (observation.get("sampled") or any(
                    any(s > 1 for s in entry.get("strides", ()))
                    for entry in observation.get("fields", ())
                )):
                    issues.setdefault("routing_values_sampled", []).append(row["path"])
                    break


def _stage_coverage(run, expected, issues):
    stages = {(s["stage"], s.get("path")): s for s in run.get("stages", ())}
    for site, declared in expected.items():
        stage = stages.get(site)
        where = {"stage": site[0], "path": site[1]}
        if stage is None:
            if declared.get("configured") is not False:
                issues.setdefault("stage_observation_missing", []).append(where)
            continue
        if stage.get("configured") is False:
            continue
        if stage.get("observability") == "unobservable":
            issues.setdefault("stage_unobservable", []).append(where)
        elif stage.get("executed") is None:
            issues.setdefault("stage_execution_unknown", []).append(where)
        elif stage.get("executed") is False:
            issues.setdefault("stage_not_observed", []).append(where)
        for receipt in stage.get("text_history", ()):
            if receipt["status"] in {"incomplete", "unresolved"}:
                issues.setdefault("text_change_unresolved", []).append(
                    {**where, "call_index": receipt["call_index"], "status": receipt["status"]}
                )

    readings = defaultdict(list)
    for arm, field in (("native", "native_decision_stages"), ("capture", "stages")):
        for stage in run.get(field, ()):
            if stage.get("stage") not in {"input_checker", "output_checker", "safety_checker", "safety_guidance"}:
                continue
            where = {"stage": stage["stage"], "path": stage.get("path"), "run": arm}
            history = stage.get("decision_history")
            if history is None:
                if stage.get("configured") and stage.get("executed") and stage.get("decision") is None:
                    issues.setdefault("checker_decision_unresolved", []).append(
                        {**where, "source": "stage", "status": "missing"}
                    )
                continue
            for receipt in history:
                kind = receipt.get("decision")
                item = {**where, **receipt}
                if kind is None or receipt.get("status") != "observed":
                    # Pipelines with no checker commonly expose an empty public field.
                    if stage.get("configured") is not False or receipt.get("status") == "malformed":
                        issues.setdefault("checker_decision_unresolved", []).append(item)
                else:
                    readings[(stage["stage"], stage.get("path"))].append(item)
    for (name, path), receipts in readings.items():
        if len({r["decision"] for r in receipts}) > 1:
            issues.setdefault("checker_decisions_differ", []).append(
                {"stage": name, "path": path, "observations": receipts}
            )


def coverage_diagnostics(runs, inventory, cases, filters, observed_decisions):
    """Reference the original trace by JSON Pointer; count each issue once per case."""
    expected = {(s["stage"], s.get("path")): s for s in inventory}
    paths = set()
    for run in runs:
        for stage in run.get("stages", ()):
            expected.setdefault((stage["stage"], stage.get("path")), stage)
        paths.update(layer["path"] for layer in run.get("layers") or () if layer.get("alias_of") is None)
    unresolved = defaultdict(list)
    for decision in observed_decisions:
        if decision.get("path") is None:
            for case_id in decision["case_ids"]:
                unresolved[case_id].append({"stage": decision["stage"], "decision": decision["decision"]})
    active = {k: filters[k] for k in ("module", "block", "stream") if filters.get(k)}
    for key, default in (("noise_min", 0.0), ("noise_max", 1.0)):
        if filters.get(key) is not None and filters[key] != default:
            active[key] = filters[key]
    reviews = {case["case_id"]: case for case in cases}
    counts = Counter()
    details = []
    for index, run in enumerate(runs):
        case_id = run["case_id"]
        case = reviews[case_id]
        issues = {}
        _layer_coverage(run, paths, issues)
        scalar = _scalar_coverage(run, issues)
        _stage_coverage(run, expected, issues)
        _routing_coverage(run, issues)
        if active:
            issues["capture_filters_active"] = True
        if case.get("review_status") != "accepted":
            issues["outcome_unreviewed"] = case.get("review_status") or "unknown"
        if not case.get("outcomes") or "unknown" in case["outcomes"]:
            issues["outcome_unknown"] = True
        parity = run.get("parity") or {}
        if parity.get("passed") is not True:
            issues["parity_failed" if parity.get("passed") is False else "parity_unknown"] = True
        if parity.get("public_checker_decisions_equal") is False:
            issues["public_checker_decisions_differ"] = True
        if unresolved[case_id]:
            issues["public_decision_provider_unknown"] = unresolved[case_id]
        counts.update(issues.keys())
        details.append({"case_id": case_id, "trace_pointer": f"/runs/{index}",
                        "scalar_statistics": scalar, "issues": issues})
    return {
        "active_filters": active, "case_counts_by_issue": dict(sorted(counts.items())),
        "cases": details,
        "scope": "Counts refer to distinct cases. Forward counts cover registered module calls. "
                 "Scalar exactness covers elements of the selected stream. Directional vectors use pooled samples. "
                 "Functional operations, direct methods, fused kernels, and external services can hide activity.",
    }
