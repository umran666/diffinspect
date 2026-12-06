"""Place declared local stage roles in the pipeline while preserving unknown provider timing."""


_ROLE_PHASE = {
    "input_checker": "pre_generation",
    "input_validation": "pre_generation",
    "prompt_rewriter": "pre_generation",
    "prompt_preprocessing": "pre_generation",
    "tokenizer": "pre_generation",
    "text_encoder": "pre_generation",
    "denoiser": "denoising",
    "sampler": "denoising",
    "noise_coordinate": "denoising",
    "guidance": "denoising",
    "decoder": "post_generation",
    "output_checker": "post_generation",
    "decoded_image": "post_generation",
}


def _stage_phase(row, denoisers, inventory_sites, is_fixture):
    stage, path = row["stage"], row.get("path")
    source_only = row.get("capture_runs") == 0 and (stage, path) not in inventory_sites
    if row.get("record_kind") == "decision_provider" or (
        row.get("decision_observations") and (path is None or source_only)
    ):
        # A pipeline return exposes a decision while leaving its provider's timing unknown.
        return None
    if is_fixture and stage == "conditioning_projection" and path == "_condition":
        return "pre_generation"
    if stage in {"conditioning_projection", "text_tokens", "attention_probabilities"}:
        if path and any(path.startswith((root + ".", root + " (")) for root in denoisers):
            return "denoising"
    # The same image preprocessor can serve both input image encoding and the output checker.
    return _ROLE_PHASE.get(stage)


def annotate_stage_phases(inventory, stages, *, is_fixture=False):
    """Return annotated copies of configuration and execution rows for a saved trace."""
    denoisers = {s["path"] for s in [*inventory, *stages] if s["stage"] == "denoiser" and s.get("path")}
    inventory_sites = {(s["stage"], s.get("path")) for s in inventory}

    def annotate(rows):
        return [{**row, "phase": _stage_phase(row, denoisers, inventory_sites, is_fixture)} for row in rows]

    return annotate(inventory), annotate(stages)
