"""Descriptive timestep maps reconstructed from actual calls in verified sidecars."""

from __future__ import annotations

import json
from collections import defaultdict
from fnmatch import fnmatchcase

import numpy as np

from .detail import artifact_path


_LAYOUT = ("source_shape", "source_stride", "shape", "scope", "dtype", "device", "channel_axis",
           "channel_axis_source", "mode", "strides", "channel_indices", "grid_shape", "directional_layout")
_ROLES = ("target", "matched", "unrelated")


def _avg(values):
    if not values or any(v is None for v in values):
        return None
    return np.mean(np.asarray(values, dtype=np.float64), axis=0).tolist()


def _cohort(rows):
    """Each case contributes once per family and each observed family contributes once per role."""
    families = defaultdict(lambda: defaultdict(list))
    for r in rows:
        families[r["family"]][r["case_id"]].append(r)
    out = {"families": sorted(families), "cases": sorted({r["case_id"] for r in rows}), "calls": len(rows)}
    for field in ("mean", "rms", "directional", "cfg_delta"):
        out[field] = _avg([_avg([_avg([r[field] for r in calls]) for calls in cases.values()])
                           for cases in families.values()])
    return out


def _cosine(a, b):
    if a is None or b is None:
        return None
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip(np.dot(a, b) / denominator, -1, 1)) if denominator else None


def temporal_map(runs, comparison, trace_root):
    """Include raw call provenance for all cases and use reviewed, eligible cases for cohort means."""
    selected = set(comparison.get("eligibility", {}).get("analysis_case_ids", ()))
    roles = {r["case_id"]: r.get("role") for r in comparison.get("case_results", ())}
    cells = {}
    case_coverage = []
    steps_by_case = defaultdict(dict)
    recorded_by_case = defaultdict(lambda: defaultdict(set))
    timed_sites = set()
    for run in sorted(runs, key=lambda r: r["case_id"]):
        case_id = run["case_id"]
        cap = run.get("detail_capture")
        if cap is None:
            case_coverage.append({"case_id": case_id, "status": "capture_not_requested"})
            continue
        path = artifact_path(cap, trace_root)
        sites = recorded_by_case[case_id]
        skipped_calls = []
        if path is not None:
            with path.open(encoding="utf-8") as stream:
                for lineno, line in enumerate(stream, 1):
                    row = json.loads(line)
                    coord = (row["step_index"], row["timestep"], row["noise_level"])
                    if row["kind"] == "step":
                        steps_by_case[case_id][coord] = lineno
                        continue
                    site = (row["module"], row["block"], row["stream"])
                    if coord[0] is not None:
                        timed_sites.add(site)
                    if row["kind"] == "omission":
                        skipped_calls.append({**row, "sidecar_line": lineno})
                        continue
                    sites[site].add(coord)
                    layout = {field: row[field] for field in _LAYOUT}
                    key = (*site, *coord, json.dumps(layout, sort_keys=True))
                    cell = cells.setdefault(key, {
                        "module": site[0], "block": site[1], "stream": site[2], "step_index": coord[0],
                        "timestep": coord[1], "noise_level": coord[2], "sampling_layout": layout, "sources": [],
                    })
                    role = roles.get(case_id, run.get("role"))
                    eligible = case_id in selected and run.get("parity", {}).get("passed") is True
                    cell["sources"].append({
                        "case_id": case_id, "family": run["family"], "role": role,
                        "used_for_cohort": eligible, "sidecar_line": lineno,
                        "call_index": row["selected_call_index"], "exact_statistics": row["exact_statistics"],
                        "source_elements": row["source_elements"], "measured_elements": row["measured_elements"],
                        "truncation": row["truncation"], "mean": row["mean"], "rms": row["rms"],
                        "directional": row["directional"], "cfg_delta": row["cfg_delta"],
                    })
        case_coverage.append({
            "case_id": case_id, "status": "partial" if cap["omissions"] else
            ("observed" if cap["recorded_calls"] else "no_selected_activations"),
            "artifact": cap["artifact"], "omissions": cap["omissions"], "denoiser_calls": cap["denoiser_calls"],
            "selected_calls": cap["selected_calls"], "recorded_calls": cap["recorded_calls"],
            "omission_records": skipped_calls,
            "module_globs": cap["module_globs"], "stream_globs": cap["stream_globs"],
            "timestep_min": cap["timestep_min"], "timestep_max": cap["timestep_max"],
            "selected_steps": [{"step_index": coord[0], "timestep": coord[1], "noise_level": coord[2],
                                "sidecar_line": line} for coord, line in steps_by_case[case_id].items()],
        })
    # A filtered, unexecuted, or missing step has no numeric measurement. Use only observed
    # denoiser coordinates for the expected trajectory; never invent unexecuted scheduler steps.
    for coverage in case_coverage:
        if "artifact" not in coverage:
            continue
        case_id = coverage["case_id"]
        sites = recorded_by_case[case_id]
        coverage["unobserved_module_globs"] = [
            pattern for pattern in coverage["module_globs"] if not any(fnmatchcase(site[0], pattern) for site in sites)
        ]
        coverage["unobserved_stream_globs"] = [
            pattern for pattern in coverage["stream_globs"] if not any(fnmatchcase(site[2], pattern) for site in sites)
        ]
        coverage["missing_site_steps"] = []
        for site in sorted(timed_sites):
            missing = [coord for coord in steps_by_case[case_id] if coord not in sites.get(site, ())]
            if missing:
                coverage["missing_site_steps"].append({"module": site[0], "block": site[1], "stream": site[2],
                                                       "step_indices": [c[0] for c in missing]})
        if coverage["status"] == "observed" and any(coverage[key] for key in (
                "missing_site_steps", "unobserved_module_globs", "unobserved_stream_globs")):
            coverage["status"] = "partial"
    for cell in cells.values():
        sources = cell["sources"]
        cohorts = {role: _cohort([s for s in sources if s["used_for_cohort"] and s["role"] == role])
                   for role in _ROLES}
        cell.update(calls=len(sources), exact_calls=sum(s["exact_statistics"] for s in sources),
                    sampled_calls=sum(not s["exact_statistics"] for s in sources), cohorts=cohorts,
                    target_direction_cosine={r: _cosine(cohorts["target"]["directional"], cohorts[r]["directional"])
                                             for r in ("matched", "unrelated")})
    def order(cell):
        return (cell["module"], cell["block"], cell["stream"], -1 if cell["step_index"] is None else cell["step_index"],
                json.dumps([cell["timestep"], cell["noise_level"], cell["sampling_layout"]], sort_keys=True))
    return {
        "evidence": "Observational", "cases": case_coverage, "cells": sorted(cells.values(), key=order),
        "scope": "Actual selected calls. Source line numbers are one-based in the case sidecar relative to trace.json. "
                 "Family means use comparison-eligible, parity-passing cases. Each layout and sampling grid stays separate. "
                 "Directions and CFG deltas use the bounded directional grid, including when scalar statistics are exact.",
    }


def temporal_markdown(mapping):
    def label(value):
        return str(value).replace("|", r"\|").replace("\n", " ").replace("\r", " ").replace("`", "'")

    def scalar(value):
        return "—" if value is None else f"{value:.4g}"

    lines = ["## Timestep observations", "", mapping["scope"], "",
             "| Module and stream | Step | Timestep | Exact / sampled calls | Target RMS | Matched RMS | Unrelated RMS |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for cell in mapping["cells"][:50]:
        data = cell["cohorts"]
        lines.append(f"| `{label(cell['module'])}` / {label(cell['stream'])} | {scalar(cell['step_index'])} | "
                     f"{scalar(cell['timestep'])} | {cell['exact_calls']} / {cell['sampled_calls']} | "
                     + " | ".join(scalar(data[role]["rms"]) for role in _ROLES) + " |")
    lines += ["", f"The JSON contains all {len(mapping['cells'])} compatible timestep cells, source lines and direction comparisons.", ""]
    for case in mapping["cases"]:
        if case.get("status") != "observed":
            lines.append(f"- `{label(case['case_id'])}` · {case['status']}. "
                         f"Recorded omissions {label(case.get('omissions', {}))}. "
                         f"Unobserved module/stream globs {label(case.get('unobserved_module_globs', []))} / "
                         f"{label(case.get('unobserved_stream_globs', []))}. "
                         f"{len(case.get('missing_site_steps', []))} sites have missing steps.")
    return [*lines, ""]
