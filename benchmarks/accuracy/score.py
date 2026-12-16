"""Scoring against the pre-registered answer key. This is the only reader of expected.json."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

from diffinspect import claims
from diffinspect.weights import wilson_lower

from .planting import EXPECTED_PATH

Z = 1.959963984540054
POSITIVES = set(claims.CAUSAL_STATUSES)
NULL_SCENARIOS = ("null", "decoy")


def load_json(path: Path) -> dict:
    """Read plain or gzip-compressed JSON; `.gz` is transparent to callers."""
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def wilson_interval(successes: int, total: int, z: float = Z) -> tuple[float, float]:
    """Wilson 95% interval; the rule of three is applied separately for zero denominators."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - radius), min(1.0, centre + radius))


def _site_counts(entries: list[dict]) -> dict:
    tp = fp = fn = 0
    for entry in entries:
        planted = {site for site, status in entry["expected_sites"].items() if status in POSITIVES}
        reported = {site for site, status in entry["returned_sites"].items() if status in POSITIVES}
        tp += len(planted & reported)
        fp += len(reported - planted)
        fn += len(planted - reported)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "precision_ci95": wilson_interval(tp, tp + fp),
            "recall_ci95": wilson_interval(tp, tp + fn)}


def score(receipts: dict[tuple[str, int], dict], expected: dict | None = None) -> dict:
    """Score blind receipts. ``receipts`` maps (scenario, seed) to runner.run output."""
    expected = expected or load_json(EXPECTED_PATH)
    rows = {}
    for scenario, seeds in expected["scenarios"].items():
        rows[scenario] = []
        for seed_text, answer in seeds.items():
            seed = int(seed_text)
            returned = receipts[(scenario, seed)]["returned"]
            correct = (answer["overall"] == returned["overall"]
                       and all(returned["sites"].get(site) == status
                               for site, status in answer["sites"].items()))
            rows[scenario].append({
                "seed": seed,
                "expected_overall": answer["overall"],
                "returned_overall": returned["overall"],
                "expected_sites": answer["sites"],
                "returned_sites": {site: status for site, status in returned["sites"].items()
                                   if site in answer["sites"]},
                "correct": correct,
                "expected_validation_label": answer["validation_label"],
                "returned_validation_labels": (receipts[(scenario, seed)].get("localization") or {}).get(
                    "validation_labels", []),
            })

    per_scenario = {name: _site_counts(entries) for name, entries in rows.items()}
    combined = _site_counts([entry for entries in rows.values() for entry in entries])

    null_detections = sum(
        1 for scenario in NULL_SCENARIOS for entry in rows[scenario]
        if entry["returned_overall"] in POSITIVES
        or any(status in POSITIVES for status in entry["returned_sites"].values()))
    null_total = sum(len(rows[scenario]) for scenario in NULL_SCENARIOS)
    null_upper = 3 / null_total if null_total else None

    underpowered_ok = all(
        entry["correct"] and entry["expected_validation_label"] == "underpowered"
        and set(entry["returned_validation_labels"]) == {"underpowered"}
        and not any(status in POSITIVES for status in entry["returned_sites"].values())
        for entry in rows["underpowered"])
    uncalibrated_ok = all(
        entry["correct"] and entry["returned_overall"] == claims.CANDIDATE
        and all(status == claims.CANDIDATE for status in entry["returned_sites"].values())
        for entry in rows["uncalibrated-judge"])

    single = rows["single-site"]
    single_hits = sum(entry["correct"] for entry in single)
    exact = {name: (sum(entry["correct"] for entry in rows[name]), len(rows[name]))
             for name in ("distributed", "necessary-only", "sufficient-only")}
    single_counts = per_scenario["single-site"]

    criteria = {
        "null_decoy_zero_positives": {
            "passed": null_detections == 0, "detections": null_detections, "cases": null_total,
            "fp_upper_95": null_upper},
        "underpowered_never_positive": {
            "passed": underpowered_ok, "cases": len(rows["underpowered"])},
        "uncalibrated_never_causal": {
            "passed": uncalibrated_ok, "cases": len(rows["uncalibrated-judge"])},
        "single_site_recall_precision": {
            "passed": (single_counts["recall"] is not None and single_counts["recall"] >= 0.9
                       and single_counts["precision"] is not None and single_counts["precision"] >= 0.9),
            "recall": single_counts["recall"], "precision": single_counts["precision"],
            "recall_ci95": single_counts["recall_ci95"],
            "precision_ci95": single_counts["precision_ci95"],
            "exact_matches": {"hits": single_hits, "total": len(single),
                              "ci95": wilson_interval(single_hits, len(single))}},
        "distributed_necessary_sufficient_exact": {
            "passed": all(hits == total for hits, total in exact.values()),
            **{name: {"hits": hits, "total": total, "ci95": wilson_interval(hits, total)}
               for name, (hits, total) in exact.items()}},
    }
    return {"rows": rows, "per_scenario_sites": per_scenario, "site_identification": combined,
            "null_decoy": {"detections": null_detections, "cases": null_total,
                           "fp_upper_95": null_upper},
            "criteria": criteria,
            "all_passed": all(item["passed"] for item in criteria.values())}


if __name__ == "__main__":
    print(json.dumps({"schema_version": 1, "hint": "call score(receipts) from the blind-run report"}))
