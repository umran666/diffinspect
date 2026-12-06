"""Build a replayable observational report from a trace and its evidence files."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .label_providers import label_cases
from .localization import rank_localization
from .localization_baselines import compare_baselines
from .localization_validation import capture_executions, execution_overlap, validate_localization
from .records import atomic_write, file_hash, sha


def check_paths(args, outputs):
    if args.command == "localize" and args.reviews and "human" not in (args.label_provider or ()):
        raise ValueError("Use --label-provider human to apply --reviews during localization.")
    inputs = [getattr(args, key, None) for key in ("trace", "prompts", "reviews", "labels", "family_split")]
    inputs.extend(getattr(args, "shard", ()))
    inputs.extend(args.replicate)
    inputs.extend(path for pair in args.replicate_with_labels for path in pair)
    if {p.resolve() for p in inputs if p} & {p.resolve() for p in outputs}:
        raise ValueError("Select localization outputs distinct from the trace, label and prompt inputs.")
    if args.reliability_top_k < 1 or not 0 <= args.split_seed < 2**63:
        raise ValueError("Reliability top-k must be positive and split seed must be in [0, 2^63).")


def _protect_artifacts(trace, root, output):
    paths = set()
    for row in trace["runs"]:
        for artifact in (row.get("native_image"), row.get("capture_image"),
                         (row.get("detail_capture") or {}).get("artifact")):
            if artifact:
                paths.add(artifact["path"])
    if any((root / path).resolve() == output for path in paths):
        raise ValueError("Select a localization output distinct from the trace's evidence files.")


def _detail_runs(trace, mapping):
    from .layers import _interval

    by_case = defaultdict(list)
    for cell in mapping["cells"]:
        site = {k: cell[k] for k in ("module", "block", "stream", "step_index", "timestep",
                                     "noise_level", "sampling_layout")}
        layout = site["sampling_layout"]
        site.update(noise_interval=_interval(site["noise_level"]), directional_layout=layout["directional_layout"],
                    shape=layout["shape"])
        for obs in cell["sources"]:
            record = {k: obs[k] for k in ("mean", "rms", "directional", "cfg_delta", "source_elements",
                                           "measured_elements", "truncation")}
            by_case[obs["case_id"]].append({**site, **record, "calls": 1, "sampled_calls": int(not obs["exact_statistics"]),
                                            "exact_calls": int(obs["exact_statistics"]), "sidecar_lines": [obs["sidecar_line"]]})
    return [{**r, "timestep_regions": by_case[r["case_id"]]} for r in trace["runs"]]


def _capture_rows(trace, path, mapping=None):
    from .temporal import temporal_map

    if mapping is None and any("detail_capture" in row for row in trace["runs"]):
        mapping = temporal_map(trace["runs"], {}, path.parent)
    if mapping is not None:
        return _detail_runs(trace, mapping), mapping["cases"]
    if any("timestep_regions" in row for row in trace["runs"]):
        raise ValueError("Exact timestep sidecar rows must be reconstructed from verified detail capture.")
    return trace["runs"], []


def _capture_configuration(trace):
    code = trace.get("code", {})
    if not (trace["model"].get("revision") and code.get("source_tree_sha256") and code.get("packages")
            and trace.get("settings") and trace.get("filters") and trace.get("input_sha256")):
        raise ValueError("Pooling capture shards requires checkpoint, code, runtime, settings and input provenance.")
    return ([trace.get(k) for k in ("validation_kind", "model", "settings", "filters", "inventory", "prompt_storage")],
            [code.get(k) for k in ("source_tree_sha256", "packages", "platform", "python", "torch_threads")])


def _ranking(trace, path, args, labels_path, *, mapping=None, reviews=None, shards=(), output=None, family_split=None,
             family_split_sha256=None, replication=False):
    from .cli import _apply_reviews, load_trace
    from .dossier import checksum

    runs, coverage = _capture_rows(trace, path, mapping)
    executions = capture_executions(trace)
    trace_hash = file_hash(path)
    sources = []
    if shards:
        config = _capture_configuration(trace)
        runs, coverage = list(runs), list(coverage)

        def receipt(batch, digest):
            return {"trace_sha256": digest, "input_sha256": batch["input_sha256"],
                    "case_ids_in_trace_order": [r["case_id"] for r in batch["runs"]]}

        sources.append(receipt(trace, trace_hash))
        seen = {r["case_id"] for r in runs}
        for next_path in shards:
            batch = load_trace(next_path)
            _protect_artifacts(batch, next_path.parent, output)
            if _capture_configuration(batch) != config:
                raise ValueError("Capture shards differ in checkpoint, runtime or capture configuration.")
            case_ids = [r["case_id"] for r in batch["runs"]]
            if len(set(case_ids)) != len(case_ids) or not seen.isdisjoint(case_ids):
                raise ValueError("Capture shards must have distinct case IDs.")
            seen.update(case_ids)
            executions.extend(capture_executions(batch))
            batch_runs, batch_coverage = _capture_rows(batch, next_path)
            runs.extend(batch_runs)
            coverage.extend(batch_coverage)
            sources.append(receipt(batch, file_hash(next_path)))
        sources.sort(key=lambda s: s["trace_sha256"])
        coverage.sort(key=lambda s: s["case_id"])
        overlap, case_ids = execution_overlap(executions)
        if overlap:
            raise ValueError(f"Cannot pool indistinguishable capture executions {case_ids}: {overlap}.")
    trace = {**trace, "runs": runs}
    if reviews and "human" in (args.label_provider or []):
        trace["runs"] = [r.copy() for r in runs]
        _apply_reviews(trace, reviews)
    labels = label_cases(trace, labels_path=labels_path, providers=args.label_provider)
    ranking = rank_localization(trace, labels, split_seed=args.split_seed, family_split=family_split,
                                replication=replication)
    code, model = trace.get("code", {}), trace["model"]
    context = {"trace_sha256": None if sources else trace_hash, "input_sha256": None if sources else trace.get("input_sha256"),
               "model": {k: model.get(k) for k in ("checkpoint", "revision", "backend", "pipeline", "noise_coordinate",
                                                     "pipeline_config_revision", "scheduler", "scheduler_config", "dtype", "device")},
               "code_sha256": code.get("source_tree_sha256"), "torch_threads": code.get("torch_threads"),
               "capture_executions": sorted(executions, key=lambda row: row["case_id"]),
               "runtime_packages": code.get("packages"),
               "settings": trace.get("settings"), "filters": trace.get("filters"),
               "label_providers": labels["provider_configuration"],
               "labels_sha256": labels["labels_sha256"],
               "reviews_sha256": file_hash(reviews) if reviews and "human" in (args.label_provider or []) else None}
    if sources:
        context.update(cohort_sha256=checksum(sources), capture_shards=sources)
    if family_split is not None:
        context["family_split_sha256"] = family_split_sha256
    if (trace.get("validation_kind") == "fixture" and model.get("backend") == "fixture"
            and model.get("checkpoint") == "fixture:shapes" and model.get("revision") == "shapes-v2"):
        from .fixtures import load_fixture
        context["planted_region"] = load_fixture("fixture:shapes").metadata["planted_region"]
    ranking["context"] = context
    ranking["detail_coverage"] = coverage
    return ranking, labels


def write_localization(trace, path, output, args, *, mapping=None):
    from .cli import load_trace

    out = output.resolve()
    _protect_artifacts(trace, path.parent, out)
    family_split = None
    split_sha256 = None
    if getattr(args, "family_split", None):
        split_bytes = args.family_split.read_bytes()
        family_split = json.loads(split_bytes.decode("utf-8-sig"))
        if not isinstance(family_split, dict):
            raise ValueError("A family split must be a JSON object.")
        split_sha256 = sha(split_bytes)
    ranking, labels = _ranking(trace, path, args, args.labels, mapping=mapping, reviews=args.reviews,
                               shards=getattr(args, "shard", ()), output=out, family_split=family_split,
                               family_split_sha256=split_sha256)
    replications = []
    replication_inputs = [(p, args.labels) for p in args.replicate] + args.replicate_with_labels
    cohort_hashes = {s["trace_sha256"] for s in ranking["context"].get("capture_shards", ())}
    for other_path, other_labels in replication_inputs:
        other = load_trace(other_path)
        _protect_artifacts(other, other_path.parent, out)
        other_digest = file_hash(other_path)
        if other_digest in cohort_hashes:
            # A constituent capture cannot independently replicate its own pooled analysis.
            other_ranking = {"context": {"trace_sha256": other_digest, "model": ranking["context"]["model"]}}
            if family_split is not None:
                other_ranking["context"]["family_split_sha256"] = split_sha256
        else:
            other_ranking, _ = _ranking(other, other_path, args, other_labels, family_split=family_split,
                                        family_split_sha256=split_sha256, replication=True)
        replications.append(other_ranking)
    validation = validate_localization(ranking, replications=replications, top_k=args.reliability_top_k)
    validation["baseline_comparison"] = compare_baselines(ranking, top_k=args.reliability_top_k)
    for result, other in zip(validation["replications"], replications):
        result["context"] = other["context"]
        if family_split is not None and "split" in other:
            result["family_split"] = other["split"]
    sites = {s["site_id"]: s for s in ranking["sites"]}
    module_tests = {m["discovery_best_site_id"]: m for m in validation["top_modules"]}
    top = []
    for module in ranking["module_ranking"][:args.reliability_top_k]:
        site = sites[module["best_site_id"]]
        top.append({**module, **{k: site[k] for k in ("block", "stream", "noise_interval", "timestep", "step_index", "feature", "status")},
                    "discovery_families": site["discovery"]["family_count"],
                    "heldout_families": site["heldout"]["family_count"],
                    "heldout_interval_95": site["heldout"]["interval_95"],
                    "heldout_familywise_p": module_tests[site["site_id"]]["heldout_familywise_p"]})
    excluded = {row["case_id"] for row in ranking["excluded_cases"]}
    eligible_signals = {row["signal"] for row in ranking["cases"] if row["case_id"] not in excluded}
    if not sites:
        status = "no comparable captured activations"
    elif not eligible_signals:
        status = "no eligible labeled cases"
    elif len(eligible_signals) == 1:
        status = "insufficient contrast: one eligible signal class"
    elif not top:
        status = "insufficient matched discovery families"
    else:
        status = "ranked on discovery families"
    summary = {"evidence": ranking["evidence"], "status": status, "signal_counts": labels["signal_counts"],
               "measured_sites": len(sites), "ranked_sites": len(ranking["ranked_site_ids"]),
               "ranked_modules": len(ranking["module_ranking"]), "top_modules": top,
               "family_stability": validation["family_stability"]["status"],
               "heldout_test_status": validation["negative_control"]["status"],
               "heldout_tested_sites": validation["negative_control"]["testable_sites"],
               "heldout_familywise_detections": validation["negative_control"]["observed_familywise_detections"]}
    from importlib.metadata import version
    directory = Path(__file__).parent
    analysis = {"source_sha256": {name: file_hash(directory / name) for name in (
                    "label_providers.py", "localization.py", "localization_baselines.py", "localization_validation.py", "localization_report.py",
                    "comparison.py", "dossier.py", "temporal.py", "records.py", "cli.py")},
                "packages": {p: version(p) for p in ("numpy", "scipy")}}
    report = {"schema_version": 1, "summary": summary, "analysis": analysis, "labels": labels,
              "ranking": ranking, "validation": validation}
    # Compact arrays keep stored measurements practical for all-layer scans.
    atomic_write(output, (json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8"))
    return summary
