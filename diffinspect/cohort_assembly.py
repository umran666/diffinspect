"""Assemble existing captures into a portable, digest-verified comparison trace."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path

from .records import load_trace_snapshot, register_trace_verifier, verify_trace
from .dossier import checksum
from .localization_report import _capture_configuration
from .localization_validation import capture_executions, execution_overlap


def compact_sources(sources):
    """Return the capture receipts shared with offline multi-shard localization."""
    fields = ("trace_sha256", "input_sha256", "case_ids_in_trace_order")
    ordered = sorted(sources, key=lambda source: source["trace_sha256"])
    return [{key: source[key] for key in fields} for source in ordered]


def _snapshot_digest(trace):
    # Each row digest covers its relocated file references and all recorded evidence.
    # Header and source metadata are small even when the activation rows are large.
    header = {key: value for key, value in trace.items() if key not in {"runs", "cohort_assembly"}}
    manifest = trace["cohort_assembly"]
    return checksum({"header": header, "sources": manifest["sources"], "rows": manifest["rows"]})


def verify_assembly(trace):
    """Bind each assembled case to its declared source row and cohort digest."""
    manifest = trace["cohort_assembly"]
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1 or trace.get("input_sha256") is not None
            or {"input", "started_utc", "ended_utc", "timings"}.intersection(trace)):
        raise ValueError("Invalid cohort assembly header or single-capture provenance.")
    sources = manifest.get("sources")
    if not isinstance(sources, list) or len(sources) < 2:
        raise ValueError("A cohort assembly needs at least two source traces.")
    seen_sources, seen_cases = set(), set()
    origins = []
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Invalid cohort assembly source.")
        for key in ("trace_sha256", "input_sha256"):
            digest = source.get(key)
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"Invalid cohort assembly source {key}.")
        digest = source["trace_sha256"]
        ids = source.get("case_ids_in_trace_order")
        if digest in seen_sources or not isinstance(ids, list) or not ids:
            raise ValueError("Cohort assembly sources must be distinct and include their ordered case IDs.")
        seen_sources.add(digest)
        for index, case in enumerate(ids):
            if not isinstance(case, str) or not case.strip() or case in seen_cases:
                raise ValueError("Cohort assembly cases must have unique, nonempty IDs.")
            seen_cases.add(case)
            origins.append((case, digest, index))
    recorded = manifest.get("rows")
    runs = trace.get("runs")
    if (not isinstance(recorded, list) or not isinstance(runs, list)
            or len(recorded) != len(origins) or len(runs) != len(origins)):
        raise ValueError("Cohort assembly row counts disagree with the sources.")
    for (case, digest, index), receipt, run in zip(origins, recorded, runs):
        if (not isinstance(receipt, dict) or not isinstance(run, dict) or run.get("case_id") != case
                or receipt.get("case_id") != case or receipt.get("source_trace_sha256") != digest
                or type(receipt.get("source_row_index")) is not int or receipt["source_row_index"] != index):
            raise ValueError("Cohort assembly rows disagree with the original source case order.")
        if receipt.get("row_sha256") != checksum(run):
            raise ValueError(f"Cohort assembly row content differs from its receipt for {case!r}.")
    if manifest.get("cohort_sha256") != checksum(compact_sources(sources)):
        raise ValueError("Cohort assembly digest differs from its source trace receipts.")
    if manifest.get("snapshot_sha256") != _snapshot_digest(trace):
        raise ValueError("Cohort assembly settings or source metadata differ from its snapshot receipt.")


def assembly_executions(trace):
    verify_assembly(trace)
    by_case = {row["case_id"]: row for row in trace["runs"]}
    executions = []
    for source in trace["cohort_assembly"]["sources"]:
        original = {key: source.get(key) for key in ("started_utc", "ended_utc")}
        original["runs"] = [by_case[case] for case in source["case_ids_in_trace_order"]]
        executions.extend(capture_executions(original))
    return executions


def _read_shard(path):
    trace, digest = load_trace_snapshot(path)
    if "cohort_assembly" in trace:
        raise ValueError("Supply the original capture shards when assembling a cohort.")
    if not trace["runs"]:
        raise ValueError("Every capture shard must contain at least one case.")
    return digest, path.parent, trace


_TRACE_CONFIGURATION_FIELDS = ("validation_kind", "model", "settings", "filters", "inventory", "prompt_storage")
_CODE_CONFIGURATION_FIELDS = ("code.source_tree_sha256", "code.packages", "code.platform",
                              "code.python", "code.torch_threads")


def _configuration_differences(expected, actual):
    differences = [name for name, want, got in zip(_TRACE_CONFIGURATION_FIELDS, expected[0], actual[0]) if want != got]
    differences += [name for name, want, got in zip(_CODE_CONFIGURATION_FIELDS, expected[1], actual[1]) if want != got]
    return differences


def _collect_shards(paths):
    shards = sorted((_read_shard(path) for path in paths), key=lambda shard: shard[0])
    expected = _capture_configuration(shards[0][2])
    executions, case_ids, prompt_families = [], set(), {}
    for _, _, shard in shards:
        configuration = _capture_configuration(shard)
        if configuration != expected:
            differences = _configuration_differences(expected, configuration)
            raise ValueError("Capture shards differ in checkpoint, runtime or capture configuration: "
                             f"{', '.join(differences)} must match exactly across shards.")
        for row in shard["runs"]:
            case_id = row["case_id"]
            if not isinstance(case_id, str) or not case_id.strip() or case_id in case_ids:
                raise ValueError("Capture shards must have distinct, nonempty case IDs.")
            case_ids.add(case_id)
            normalized = row.get("normalized_prompt_sha256") or " ".join(row["prompt"].casefold().split())
            if prompt_families.setdefault(normalized, row["family"]) != row["family"]:
                raise ValueError("The same normalized prompt appears in different families.")
        executions.extend(capture_executions(shard))
    overlap, cases = execution_overlap(executions)
    if overlap:
        raise ValueError(f"Cannot pool indistinguishable capture executions {cases}: {overlap}.")
    return shards


def _relocate(artifact, root, stage, folder, suffix):
    if artifact is None:
        return None
    # Source paths may have the same name in different capture directories. The
    # source verifier already bound this digest to this particular shard's file.
    source = (root / artifact["path"]).resolve()
    if not source.is_relative_to(root):
        raise ValueError("Capture artifact path escapes its trace directory.")
    relative = f"{folder}/{artifact['sha256']}{suffix}"
    destination = stage / relative
    if not destination.exists():
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, destination)
    return {**artifact, "path": relative}


def _assemble(shards, stage):
    common_fields = ("schema_version", "validation_kind", "model", "inventory", "settings", "filters", "prompt_storage")
    first = shards[0][2]
    cohort = {key: first[key] for key in common_fields if key in first}
    # git_head can differ across identical source trees (for example, an install
    # from a wheel). Keep only common code fields here and all originals below.
    cohort["code"] = {
        key: value for key, value in first["code"].items()
        if all(key in batch["code"] and batch["code"][key] == value for _, _, batch in shards)
    }
    cohort["input_sha256"] = None
    sources, origins, runs = [], [], []
    source_fields = ("input_sha256", "input", "code", "started_utc", "ended_utc", "timings")
    for digest, root, batch in shards:
        source = {key: batch[key] for key in source_fields if key in batch}
        sources.append({"trace_sha256": digest, **source,
                        "case_ids_in_trace_order": [run["case_id"] for run in batch["runs"]]})
        for index, run in enumerate(batch["runs"]):
            row = dict(run)
            for key in ("native_image", "capture_image"):
                row[key] = _relocate(run[key], root, stage, "images", ".png")
            if "detail_capture" in run:
                capture = run["detail_capture"]
                artifact = _relocate(capture.get("artifact"), root, stage, "activations", ".jsonl")
                row["detail_capture"] = {**capture, "artifact": artifact}
            origins.append({"case_id": run["case_id"], "source_trace_sha256": digest,
                            "source_row_index": index, "row_sha256": checksum(row)})
            runs.append(row)
    cohort["cohort_assembly"] = {"schema_version": 1, "sources": sources, "rows": origins,
                                "cohort_sha256": checksum(compact_sources(sources))}
    cohort["runs"] = runs
    cohort["cohort_assembly"]["snapshot_sha256"] = _snapshot_digest(cohort)
    # Recheck the copies; a source file can change after its initial verification.
    verify_trace(cohort, stage)
    with (stage / "trace.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(cohort, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def assemble_cohort(trace_paths: Iterable[str | Path], out_dir: str | Path) -> Path:
    """Publish a new trace directory from at least two compatible capture files."""
    paths = [Path(path).resolve(strict=True) for path in trace_paths]
    if len(paths) < 2:
        raise ValueError("Cohort assembly requires at least two capture shards.")
    requested = Path(out_dir)
    if os.path.lexists(requested):
        raise ValueError("Select a new output directory for cohort assembly.")
    out = requested.resolve()
    try:
        shards = _collect_shards(paths)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Invalid capture shard metadata: {error}") from error
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".diffinspect-assemble-") as temporary:
        stage = Path(temporary)
        _assemble(shards, stage)
        if os.path.lexists(out):
            raise ValueError("The cohort output directory already exists.")
        stage.rename(out)
    return out / "trace.json"


register_trace_verifier("cohort_assembly", verify_assembly)
