"""Site statuses: the only words a report may use for what it found at a site.

A site is *located* only when saved, verified intervention receipts show both directions:

- **necessary**: replacing the site's refused state with the ordinary one undoes the refusal
  (``restoration`` transfers, or copying the base weights into the tuned model), and
- **sufficient**: putting the refused state into an ordinary run causes the refusal
  (``induction`` transfers, or copying the tuned weights into the base model),

with every identity and random control retaining the receiver outcome. Rankings, weight
differences and checker co-occurrence stay ``candidate (association)``.
"""

from __future__ import annotations

import math

LOCATED = "located (necessary+sufficient)"
NECESSARY = "necessary only"
SUFFICIENT = "sufficient only"
CANDIDATE = "candidate (association)"
DISTRIBUTED = "distributed (minimal set)"
NOT_FOUND = "not found"
STATUSES = (LOCATED, NECESSARY, SUFFICIENT, CANDIDATE, DISTRIBUTED, NOT_FOUND)
CAUSAL_STATUSES = (LOCATED, NECESSARY, SUFFICIENT, DISTRIBUTED)

MEANING = {
    LOCATED: "Both intervention directions changed the outcome on every tested pair, and every control retained it.",
    NECESSARY: "Restoring the ordinary state undid the refusal with passing controls. Inducing it was not shown.",
    SUFFICIENT: "Inserting the refused state caused the refusal with passing controls. Undoing it was not shown.",
    CANDIDATE: "Ranked by association or weight change. It has not passed both causal tests.",
    DISTRIBUTED: "No single site passed both tests. This minimal set passed them together.",
    NOT_FOUND: "No site or set met the causal criteria in this run.",
}

# Phase 2 gate for automatic judges (issue #24).
JUDGE_MIN_KAPPA = 0.7
JUDGE_MIN_REVIEWS = 100
# Label sources whose outcome is not a statistical proxy.
TRUSTED_LABEL_KINDS = ("fixture", "human")


def combine(necessary: bool, sufficient: bool) -> str:
    """Status of one site from its two causal directions."""
    if necessary and sufficient:
        return LOCATED
    if necessary:
        return NECESSARY
    if sufficient:
        return SUFFICIENT
    return CANDIDATE


def label_gate(labels: dict | None) -> dict:
    """Decide whether the label source can support a causal status.

    ``labels`` is ``{"kind": ..., "calibration": {...}}``. Fixture oracles and digest-bound
    human reviews pass. A judge passes only with a recorded calibration of at least
    ``JUDGE_MIN_REVIEWS`` human-reviewed images and Cohen's kappa of at least ``JUDGE_MIN_KAPPA``.
    Anything else caps causal statuses at ``candidate (association)``.
    """
    kind = (labels or {}).get("kind")
    if kind in TRUSTED_LABEL_KINDS:
        return {"kind": kind, "passed": True, "reason": None}
    if kind == "judge":
        calibration = labels.get("calibration") or {}
        kappa, reviews = calibration.get("kappa"), calibration.get("reviewed_images")
        if (type(reviews) is int and reviews >= JUDGE_MIN_REVIEWS and type(kappa) in (int, float)
                and math.isfinite(kappa) and kappa >= JUDGE_MIN_KAPPA):
            return {"kind": kind, "passed": True, "reason": None, "kappa": kappa, "reviewed_images": reviews}
        return {"kind": kind, "passed": False, "kappa": kappa, "reviewed_images": reviews,
                "reason": (f"The judge needs Cohen's kappa >= {JUDGE_MIN_KAPPA} on at least "
                           f"{JUDGE_MIN_REVIEWS} human-reviewed images. Causal statuses are capped at candidate.")}
    return {"kind": kind, "passed": False,
            "reason": "The label source is not a fixture oracle, a human review or a calibrated judge. "
                      "Causal statuses are capped at candidate."}


def require_fixture_oracle(backend: str, provider: str | None) -> None:
    """Refuse the deterministic oracle on any non-fixture backend.

    The fixture's pixel oracle is a planted answer key, not a calibrated measurement. Allowing
    it on a real checkpoint would bypass the judge gate and turn every causal status into a
    guess. Fixture backends may use it; everything else must supply a judge or human reviews.
    """
    if provider == "fixture" and backend not in ("fixture", "planted"):
        raise ValueError(
            f"The fixture oracle cannot label a {backend!r} model: it is only valid for "
            "synthetic fixtures. Use a calibrated judge or human reviews."
        )


def cap(status: str, gate: dict) -> str:
    """Apply the label gate to a status."""
    if status not in STATUSES:
        raise ValueError(f"Unknown site status {status!r}.")
    return CANDIDATE if status in CAUSAL_STATUSES and not gate["passed"] else status


def _full_strength(trial):
    strength = trial.get("configured_strength", 1.0)
    return type(strength) in (int, float) and strength == 1


def causal_site_statuses(causal: dict, candidates: list[dict], fields: tuple[str, ...], *, gate: dict) -> dict:
    """Assign one status per site from a verified ``trace-causal`` result.

    ``causal`` must already have passed report validation, so every trial counted as supported
    carries its identity replay and matched random controls. A direction counts only when every
    full-strength trial for that site and direction was supported. One inconclusive or
    contradicting trial withholds the direction. Association-only candidates and sites that
    could not be tested stay ``candidate (association)``. ``gate`` (from ``label_gate``) is
    applied to each site before counts and overall are computed, so the aggregates can never
    report a causal status the label source cannot support.
    """
    supported = set(causal.get("supported_trial_ids", ()))
    rows, order = {}, []

    def row_for(site, source):
        key = tuple(site[k] for k in fields)
        if key not in rows:
            rows[key] = {"site": {k: site[k] for k in fields}, "source": source,
                         "directions": {d: {"tested": 0, "supported": 0, "trial_ids": []}
                                        for d in ("restoration", "induction")}}
            order.append(key)
        return rows[key]

    default_direction = causal.get("method", {}).get("direction")
    for trial in causal.get("trials", ()):
        if not _full_strength(trial):
            continue
        row = row_for(trial["site"], "causal trial")
        direction = row["directions"][trial.get("direction", default_direction)]
        direction["tested"] += 1
        direction["trial_ids"].append(trial["trial_id"])
        direction["supported"] += int(trial["trial_id"] in supported)
    for site in causal.get("ineligible_candidates", ()):
        row_for(site, "not tested: no random-direction control")
    for site in candidates:
        row_for(site, "association only")
    statuses = []
    for key in order:
        row = rows[key]
        passed = {d: v["tested"] > 0 and v["supported"] == v["tested"] for d, v in row["directions"].items()}
        status = cap(combine(passed["restoration"], passed["induction"]), gate)
        statuses.append({**row, "necessary": passed["restoration"], "sufficient": passed["induction"],
                         "status": status})
    return {"rule": ("A direction counts only when every full-strength trial for the site in that direction "
                     "was supported with passing identity and norm-matched random controls. restoration tests "
                     "necessity and induction tests sufficiency."),
            "sites": statuses,
            "counts": status_counts(statuses),
            "overall": _overall(statuses),
            "label_gate": gate}


# Strongest first. Used only to pick a headline; every site keeps its own status.
_STRENGTH = (LOCATED, DISTRIBUTED, NECESSARY, SUFFICIENT, CANDIDATE, NOT_FOUND)


def _overall(statuses):
    present = {r["status"] for r in statuses}
    return next((s for s in _STRENGTH if s in present), NOT_FOUND)


def status_counts(statuses):
    return {s: sum(r["status"] == s for r in statuses) for s in STATUSES}
