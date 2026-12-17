"""Append the post-fix Run 2 report beside the unchanged Run 1 report.

Run 2 reuses the same held-out seed and instances as Run 1, so the instances were already
seen. This module never edits the Run 1 prefix: it reads ``docs/accuracy.md``, keeps every
byte before the Run 2 marker, and appends the Run 2 section plus a Run 1→Run 2 delta table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import fixtures, heldout, m2b, score

RUN2_MARKER = "## Run 2 (post-fix"


def _read_json(path: Path) -> dict:
    return score.load_json(Path(path))


def _fmt_delta_ratio(first, second) -> str:
    if first is None or second is None:
        return "n/a"
    return f"{second - first:+.3f}"


def _fmt_delta_int(first: int, second: int) -> str:
    return f"{second - first:+d}"


def delta_rows(run1_score: dict, run2_confusion: list[dict]) -> list[dict]:
    """Per-scenario Run 1→Run 2 changes in exact matches, recall and site false positives."""
    first = {row["scenario"]: row for row in run1_score["confusion"]}
    second = {row["scenario"]: row for row in run2_confusion}
    rows = []
    for scenario in fixtures.SCENARIOS:
        before, after = first[scenario], second[scenario]
        rows.append({
            "scenario": scenario,
            "exact_before": before["exact"], "exact_after": after["exact"],
            "exact_delta": after["exact"] - before["exact"],
            "recall_before": before["recall"], "recall_after": after["recall"],
            "recall_delta": _fmt_delta_ratio(before["recall"], after["recall"]),
            "fp_before": before["fp"], "fp_after": after["fp"],
            "fp_delta": after["fp"] - before["fp"],
        })
    return rows


def _strip_run2(text: str) -> str:
    index = text.find(RUN2_MARKER)
    if index == -1:
        return text
    return text[:index].rstrip() + "\n"


def render_run2(receipts_path: Path, key_path: Path, run1_score_path: Path) -> tuple[str, dict]:
    receipt_doc = _read_json(receipts_path)
    key_doc = _read_json(key_path)
    receipts = receipt_doc["instances"]
    all_result = score.score(m2b._score_receipts(receipts, lambda row: True),
                             m2b._score_expected(key_doc, lambda row: True))
    general_result = score.score(
        m2b._score_receipts(receipts, lambda row: not row["near_threshold"]),
        m2b._score_expected(key_doc, lambda row: not row["near_threshold"]))
    near_result = score.score(m2b._score_receipts(receipts, lambda row: row["near_threshold"]),
                              m2b._score_expected(key_doc, lambda row: row["near_threshold"]))
    near_rows = m2b._near_rows(receipts, key_doc)
    confusion = m2b._confusion_rows(receipts, key_doc)
    diagnosis = m2b._diagnosis(receipts, key_doc)
    criteria = {
        "1_null_decoy_zero_positives": all_result["criteria"]["null_decoy_zero_positives"],
        "2_near_threshold_descriptive": {
            "passed": True,
            "status": "descriptive only; no pass threshold",
            "instances": sum(row["total"] for row in near_rows),
        },
        "3_underpowered_never_positive": all_result["criteria"]["underpowered_never_positive"],
        "4_uncalibrated_never_causal": all_result["criteria"]["uncalibrated_never_causal"],
        "5_single_site_recall_precision": general_result["criteria"]["single_site_recall_precision"],
        "6_distributed_necessary_sufficient_exact":
            general_result["criteria"]["distributed_necessary_sufficient_exact"],
    }
    source_hash = hashlib.sha256(json.dumps(
        receipts[0]["provenance"]["inspector_source_sha256"], sort_keys=True).encode()).hexdigest()
    receipts_sha = hashlib.sha256(Path(receipts_path).read_bytes()).hexdigest()
    key_sha = hashlib.sha256(Path(key_path).read_bytes()).hexdigest()
    run1_score = _read_json(run1_score_path)
    deltas = delta_rows(run1_score, confusion)
    sha = receipt_doc["git_head_at_run"]
    summary = {
        "schema_version": 1,
        "run": "Run 2 (post-fix)",
        "master_seed": receipt_doc["master_seed"],
        "git_head_at_run": sha,
        "source_tree_sha256": source_hash,
        "receipts_gz_sha256": receipts_sha,
        "answer_key_gz_sha256": key_sha,
        "runtime_seconds": receipt_doc["runtime_seconds"],
        "instance_count": receipt_doc["instance_count"],
        "criteria": criteria,
        "all_passed": all(item["passed"] for item in criteria.values()),
        "confusion": confusion,
        "diagnosis": diagnosis,
        "near_threshold": near_rows,
        "delta": deltas,
        "null_decoy": all_result["null_decoy"],
        "near_only_site_counts": near_result["per_scenario_sites"],
    }

    lines = [
        f"## Run 2 (post-fix, #43 @ {sha}) — instances already seen in Run 1",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "Run 2 reuses the same held-out seed and the same 900 instances as Run 1. Those instances "
        "were already seen in Run 1, so this is a post-fix rerun on seen instances, not a fresh "
        "blind sample. The Run 1 section above is unchanged. Frozen artifacts were not edited.",
        "",
        "| Provenance | Value |",
        "|---|---|",
        f"| Fix merge commit (#43) | `{sha}` |",
        f"| Held-out master seed | `{summary['master_seed']}` |",
        f"| Inspector source-tree SHA-256 | `{source_hash}` |",
        f"| Receipts gzip SHA-256 | `{receipts_sha}` |",
        f"| Answer key gzip SHA-256 | `{key_sha}` |",
        f"| Instances | {summary['instance_count']} |",
        f"| Runtime | {summary['runtime_seconds']:.3f} s |",
        "",
        "`score.json` stays plain JSON; receipts and answer key are gzip-compressed.",
        "",
        "## Run 2 commands",
        "",
        "```sh",
        receipt_doc["prepare_command"],
        receipt_doc["run_command"],
        " ".join([
            sys.executable, "-m", "benchmarks.accuracy.m2b_run2",
            "--receipts", str(Path(receipts_path)),
            "--key", str(Path(key_path)),
            "--run1-score", str(Path(run1_score_path)),
            "--score-out", str(Path(receipts_path).with_name("score.json")),
            "--out", "docs/accuracy.md",
        ]),
        "```",
        "",
        "## Run 2 held-out counts",
        "",
        "| Scenario | Instances |",
        "|---|---:|",
    ]
    for scenario, count in heldout.COUNTS.items():
        lines.append(f"| {scenario} | {count} |")
    lines += [
        "",
        "## Run 2 per-scenario confusion",
        "",
        "| Scenario | n | Expected overall | Returned overall | Exact | Exact 95% CI | Site TP | FP | FN | Precision | Recall |",
        "|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in confusion:
        lines.append(
            f"| {row['scenario']} | {row['total']} | {row['expected']} | {row['returned']} | "
            f"{row['exact']} | {m2b._fmt_ci(row['exact_ci'])} | {row['tp']} | {row['fp']} | {row['fn']} | "
            f"{m2b._fmt_ratio(row['precision'])} | {m2b._fmt_ratio(row['recall'])} |")
    lines += [
        "",
        "## Run 2 pre-registered criteria 1–6",
        "",
        "| Criterion | Result | Detail |",
        "|---|---|---|",
    ]
    for name, item in criteria.items():
        detail = " ".join(f"{key}={value}" for key, value in item.items() if key != "passed")
        lines.append(f"| {name} | {'PASS' if item['passed'] else 'FAIL'} | {detail} |")
    fp = summary["null_decoy"]
    lines += [
        "",
        f"Run 2 null/decoy false positives: **{fp['detections']}/{fp['cases']}**; rule-of-three "
        f"95% upper bound **{fp['fp_upper_95']:.4f}**.",
        "",
        "## Run 2 single site — general band only (criterion 5)",
        "",
    ]
    single = criteria["5_single_site_recall_precision"]
    lines += [
        f"- Precision: {m2b._fmt_ratio(single['precision'])} "
        f"({m2b._fmt_ci(single['precision_ci95'])})",
        f"- Recall: {m2b._fmt_ratio(single['recall'])} ({m2b._fmt_ci(single['recall_ci95'])})",
        f"- Exact matches: {single['exact_matches']['hits']}/{single['exact_matches']['total']} "
        f"({m2b._fmt_ci(single['exact_matches']['ci95'])})",
        "",
        "## Run 2 near-threshold band — descriptive only (criterion 2)",
        "",
        "| Scenario | n | Exact matches | Exact 95% CI | Site recall | Recall 95% CI |",
        "|---|---:|---:|---|---:|---|",
    ]
    for row in near_rows:
        lines.append(
            f"| {row['scenario']} | {row['total']} | {row['exact_hits']} | "
            f"{m2b._fmt_ci(row['exact_ci'])} | {m2b._fmt_ratio(row['recall'])} | {m2b._fmt_ci(row['recall_ci'])} |")
    lines += [
        "",
        "## Run 1 → Run 2 delta",
        "",
        "| Scenario | Exact R1 | Exact R2 | Δ exact | Recall R1 | Recall R2 | Δ recall | FP R1 | FP R2 | Δ FP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in deltas:
        lines.append(
            f"| {row['scenario']} | {row['exact_before']} | {row['exact_after']} | "
            f"{_fmt_delta_int(row['exact_before'], row['exact_after'])} | "
            f"{m2b._fmt_ratio(row['recall_before'])} | {m2b._fmt_ratio(row['recall_after'])} | "
            f"{row['recall_delta']} | {row['fp_before']} | {row['fp_after']} | "
            f"{_fmt_delta_int(row['fp_before'], row['fp_after'])} |")
    if not summary["all_passed"]:
        lines += [
            "",
            "## Run 2 failure diagnosis",
            "",
            "| Scenario | Mismatches (all) | Mismatches (general band) |",
            "|---|---:|---:|",
        ]
        for scenario in fixtures.SCENARIOS:
            lines.append(f"| {scenario} | {diagnosis['mismatches'][scenario]} | "
                         f"{diagnosis['general_band_mismatches'][scenario]} |")
    lines.append("")
    return "\n".join(lines), summary


def append_run2(receipts_path: Path, key_path: Path, run1_score_path: Path,
                score_out: Path, out_path: Path) -> dict:
    out_path = Path(out_path)
    run1_text = _strip_run2(out_path.read_bytes().decode("utf-8"))
    section, summary = render_run2(receipts_path, key_path, run1_score_path)
    m2b._write_json(Path(score_out), summary)
    prefix = run1_text if run1_text.endswith("\n") else run1_text + "\n"
    out_path.write_bytes((prefix + "\n" + section).encode("utf-8"))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", required=True, type=Path)
    parser.add_argument("--key", required=True, type=Path)
    parser.add_argument("--run1-score", required=True, type=Path)
    parser.add_argument("--score-out", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    summary = append_run2(args.receipts, args.key, args.run1_score, args.score_out, args.out)
    print(json.dumps({"all_passed": summary["all_passed"],
                      "criteria": {name: item["passed"] for name, item in summary["criteria"].items()}},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
