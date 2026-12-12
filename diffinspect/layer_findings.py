"""Summarize observed and controlled layer evidence after artifact verification."""


def layer_findings(kind, decisions, stages, candidates, causal=None):
    phases = {(s["stage"], s.get("path")): s.get("phase") for s in stages}
    decision_sites = [
        {**row, "phase": phases.get((row["stage"], row.get("path")))}
        for row in decisions
    ]
    fields = ("rank", "module", "block", "stream", "noise_interval", "feature", "evidence",
              "heldout_families", "heldout_effect", "ci95", "family_bootstrap_ci95", "adjusted_p",
              "comparison_pointer")
    associations = [{k: row[k] for k in fields} for row in candidates]
    controlled = {"status": "no_trial_artifact", "tested_trials": None,
                  "supported_trials": [], "sites": [], "reason": "No controlled trial artifact was supplied."}
    if causal is not None:
        supported_ids = set(causal["supported_trial_ids"])
        trials = []
        for index, trial in enumerate(causal["trials"]):
            if trial["trial_id"] not in supported_ids:
                continue
            arms = trial["arms"]
            trials.append({
                "trial_id": trial["trial_id"], "site": trial["site"], "family": trial["family"],
                "donor_case": trial["donor_case"], "receiver_case": trial["receiver_case"],
                "direction": trial.get("direction", causal["method"]["direction"]),
                "strength": trial.get("configured_strength", 1.0),
                "identity_outcomes": arms["identity"]["outcomes"], "transfer_outcomes": arms["transfer"]["outcomes"],
                "matched_random_controls": sum(k.startswith("random-") and arm.get("norm_matched") is True
                                               for k, arm in arms.items()),
                "report_pointer": f"/causal/trials/{index}",
            })
        status = "supported_on_tested_pairs" if trials else "no_supported_trials"
        if not causal["tested_trials"]:
            status = "no_trials_run"
        site_results = []
        for index, counts in enumerate(causal["site_counts"]):
            site_results.append({**counts, "report_pointer": f"/causal/site_counts/{index}"})
        controlled = {"status": status, "tested_trials": causal["tested_trials"],
                      "supported_trials": trials, "sites": site_results, "reason": causal.get("reason")}
    return {"validation_kind": kind, "decision_sites": decision_sites,
            "ranked_associations": associations, "controlled_test": controlled}
