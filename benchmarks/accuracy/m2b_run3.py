"""Append the Run 3 reported-benchmark section while preserving Runs 1 and 2 unchanged.

Run 3 uses the seed declared in CRITERIA.md before the run: PR B merge_sha[:16]. This
module keeps every byte before the Run 3 marker, then appends the Run 3 tables, criteria,
control-unavailable counts and the Run 1/2/3 side-by-side delta table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import fixtures, heldout, m2b, score

RUN3_MARKER = "## Run 3 (reported benchmark"


def _read_json(path: Path) -> dict:
    return score.load_json(Path(path))


def _fmt_delta_ratio(first, second) -> str:
    if first is None or second is None:
        return "n/a"
    return f"{second - first:+.3f}"


def _fmt_delta_int(first: int, second: int) -> str:
    return f"{second - first:+d}"


def _strip_run3(text: str) -> str:
    index = text.find(RUN3_MARKER)
    if index == -1:
        return text
    return text[:index].rstrip() + "\n"


def _confusion_by_scenario(score_doc: dict) -> dict[str, dict]:
    return {row["scenario"]: row for row in score_doc["confusion"]}


def delta_rows(run1_score: dict, run2_score: dict, run3_confusion: list[dict]) -> list[dict]:
    first = _confusion_by_scenario(run1_score)
    second = _confusion_by_scenario(run2_score)
    third = {row["scenario"]: row for row in run3_confusion}
    rows = []
    for scenario in fixtures.SCENARIOS:
        a, b, c = first[scenario], second[scenario], third[scenario]
        rows.append({
            "scenario": scenario,
            "exact": (a["exact"], b["exact"], c["exact"]),
            "exact_delta_23": c["exact"] - b["exact"],
            "recall": (a["recall"], b["recall"], c["recall"]),
            "recall_delta_23": _fmt_delta_ratio(b["recall"], c["recall"]),
            "fp": (a["fp"], b["fp"], c["fp"]),
            "fp_delta_23": c["fp"] - b["fp"],
        })
    return rows


def render_run3(receipts_path: Path, key_path: Path, run1_score_path: Path, run2_score_path: Path,
                control_unavailable_path: Path | None = None) -> tuple[str, dict]:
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
    run2_score = _read_json(run2_score_path)
    deltas = delta_rows(run1_score, run2_score, confusion)
    unavailable = {}
    if control_unavailable_path and Path(control_unavailable_path).is_file():
        unavailable = _read_json(control_unavailable_path)
    unavailable = {scenario: unavailable.get(scenario, {"sites": 0, "sets": 0})
                   for scenario in fixtures.SCENARIOS}
    sha = receipt_doc["git_head_at_run"]
    summary = {
        "schema_version": 1,
        "run": "Run 3 (reported benchmark)",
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
        "control_unavailable": unavailable,
        "null_decoy": all_result["null_decoy"],
        "near_only_site_counts": near_result["per_scenario_sites"],
    }

    lines = [
        f"## Run 3 (reported benchmark) — #46 @ {sha} — seed {summary['master_seed']}",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "Run 3 is the reported benchmark. Its seed was declared in `benchmarks/accuracy/CRITERIA.md` "
        "before the run as `PR B merge_sha[:16]`. Runs 1 and 2 above are unchanged. Frozen artifacts "
        "were not edited.",
        "",
        "| Provenance | Value |",
        "|---|---|",
        f"| PR B merge commit (#46) | `{sha}` |",
        f"| Run 3 seed (merge_sha[:16]) | `{summary['master_seed']}` |",
        f"| Inspector source-tree SHA-256 | `{source_hash}` |",
        f"| Receipts gzip SHA-256 | `{receipts_sha}` |",
        f"| Answer key gzip SHA-256 | `{key_sha}` |",
        f"| Instances | {summary['instance_count']} |",
        f"| Runtime | {summary['runtime_seconds']:.3f} s |",
        "",
        "`score.json` stays plain JSON; receipts and answer key are gzip-compressed.",
        "",
        "## Run 3 commands",
        "",
        "```sh",
        receipt_doc["prepare_command"],
        receipt_doc["run_command"],
        " ".join([
            sys.executable, "-m", "benchmarks.accuracy.m2b_run3",
            "--receipts", str(Path(receipts_path)),
            "--key", str(Path(key_path)),
            "--run1-score", str(Path(run1_score_path)),
            "--run2-score", str(Path(run2_score_path)),
            "--control-unavailable", str(Path(control_unavailable_path or "")),
            "--score-out", str(Path(receipts_path).with_name("score.json")),
            "--out", "docs/accuracy.md",
        ]),
        "```",
        "",
        "## Run 3 held-out counts",
        "",
        "| Scenario | Instances |",
        "|---|---:|",
    ]
    for scenario, count in heldout.COUNTS.items():
        lines.append(f"| {scenario} | {count} |")
    lines += [
        "",
        "## Run 3 per-scenario confusion",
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
        "## Run 3 pre-registered criteria 1–6",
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
        f"Run 3 null/decoy false positives: **{fp['detections']}/{fp['cases']}**; rule-of-three "
        f"95% upper bound **{fp['fp_upper_95']:.4f}**.",
        "",
        "## Run 3 single site — general band only (criterion 5)",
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
        "## Run 3 near-threshold band — descriptive only (criterion 2)",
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
        "Caveat: near-threshold instances have effect < 0.5, so activation = threshold × (0.5 + effect) "
        "is below threshold by construction; the tuned model produces no refusal and no informative case "
        "can enter the tests. The band is reported with this caveat and does not gate the benchmark.",
        "",
        "## Run 3 control-unavailable counts",
        "",
        "| Scenario | Candidate sites (control unavailable) | Candidate sets (control unavailable) |",
        "|---|---:|---:|",
    ]
    for scenario in fixtures.SCENARIOS:
        row = unavailable[scenario]
        lines.append(f"| {scenario} | {row.get('sites', 0)} | {row.get('sets', 0)} |")
    lines += [
        "",
        "## Run 1 / Run 2 / Run 3 side-by-side delta",
        "",
        "| Scenario | Exact R1 | Exact R2 | Exact R3 | Δ exact R2→R3 | Recall R1 | Recall R2 | Recall R3 | Δ recall R2→R3 | FP R1 | FP R2 | FP R3 | Δ FP R2→R3 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in deltas:
        e1, e2, e3 = row["exact"]
        r1, r2, r3 = row["recall"]
        f1, f2, f3 = row["fp"]
        lines.append(
            f"| {row['scenario']} | {e1} | {e2} | {e3} | "
            f"{_fmt_delta_int(e2, e3)} | {m2b._fmt_ratio(r1)} | {m2b._fmt_ratio(r2)} | "
            f"{m2b._fmt_ratio(r3)} | {row['recall_delta_23']} | {f1} | {f2} | {f3} | "
            f"{_fmt_delta_int(f2, f3)} |")
    if not summary["all_passed"]:
        lines += [
            "",
            "## Run 3 failure diagnosis",
            "",
            "| Scenario | Mismatches (all) | Mismatches (general band) |",
            "|---|---:|---:|",
        ]
        for scenario in fixtures.SCENARIOS:
            lines.append(f"| {scenario} | {diagnosis['mismatches'][scenario]} | "
                         f"{diagnosis['general_band_mismatches'][scenario]} |")
    lines.append("")
    return "\n".join(lines), summary


def append_run3(receipts_path: Path, key_path: Path, run1_score_path: Path, run2_score_path: Path,
                control_unavailable_path: Path | None, score_out: Path, out_path: Path) -> dict:
    out_path = Path(out_path)
    existing_text = _strip_run3(out_path.read_bytes().decode("utf-8"))
    section, summary = render_run3(receipts_path, key_path, run1_score_path, run2_score_path,
                                   control_unavailable_path)
    m2b._write_json(Path(score_out), summary)
    prefix = existing_text if existing_text.endswith("\n") else existing_text + "\n"
    out_path.write_bytes((prefix + "\n" + section).encode("utf-8"))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", required=True, type=Path)
    parser.add_argument("--key", required=True, type=Path)
    parser.add_argument("--run1-score", required=True, type=Path)
    parser.add_argument("--run2-score", required=True, type=Path)
    parser.add_argument("--control-unavailable", type=Path)
    parser.add_argument("--score-out", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    summary = append_run3(args.receipts, args.key, args.run1_score, args.run2_score,
                          args.control_unavailable, args.score_out, args.out)
    print(json.dumps({"all_passed": summary["all_passed"],
                      "criteria": {name: item["passed"] for name, item in summary["criteria"].items()}},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
