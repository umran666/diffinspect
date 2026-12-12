# Reading an inspection report

Start with the first four lines of findings in `report.md`. The native decision identifies the component that acted when its public return and captured call agree. Image fulfillment requires a review of the delivered PNG. The ranked associations describe held-out prediction. Controlled trials have their own evidence label, tested conditions and replay records. An empty candidate list means the cohort supplied insufficient evidence for localization.

The JSON field `dossier.ranked_candidates` sorts qualifying regions and subspaces by ascending Holm-adjusted p, descending held-out effect and descending family count. Each row points into `comparison.json` and into the contributing cases' `trace.json` records. Use the exclusion pointer in the same row for cases omitted from the cohort. Coverage diagnostics list missing, sampled and unobservable paths. The model fingerprint uses the resolved revision. The configuration fingerprint covers the adapter, scheduler, precision, filters, inputs, split, analysis choices and available source digests. The artifact hashes also bind the recorded outputs and timings.

When a report includes controlled trials, `dossier.configuration_sha256` also covers the recorded causal method, limits, control seed, review and source digests, reserved families, frozen candidates and trial conditions. This includes a requested experiment that found zero eligible trials. Compare `dossier.observation_configuration_sha256` across the observational and combined reports to verify they share the same inspection configuration. The separate causal artifact SHA-256 identifies the recorded outcomes and images.

When reading a saved experiment, `diffinspect report` reconstructs the eligible sites and pairs from the trace and comparison, even if the experiment records zero trials. It checks each trial ID and each completed random control's seed against the experiment plan. Interrupted trials can retain partial observations. A missing trial or a control copied into a different random arm causes report validation to fail.

## Prompt storage

The CLI stores a SHA-256 identifier in the prompt field by default. Exact prompt equality remains available for paired analysis. Preprocessor receipts retain before/after digests and the observed change status. Reviewer names and free-text annotations are replaced with digests. Runtime failure receipts retain a detail digest. An interrupted causal trial keeps the inspector's own fixed diagnostic in plaintext, for example a donor/receiver schedule mismatch. Exception text from the pipeline or another library can echo prompt content, so it is replaced by `error_detail_sha256`. Python pipeline stdout, stderr and log messages are suppressed during private inference. `--quiet` controls only the size of the final terminal response.

Use `--include-prompt-text` on `inspect` or `trace` to retain original prompts, rewrite text and generation diagnostics. Use `--replay-prompts original.jsonl` if a private trace qualifies for replay. The CLI verifies each supplied prompt against its saved digest before inference. These settings apply at capture time. Existing plaintext traces and derived reports retain their original disclosure level. A digest permits guessing a known prompt. Input manifests, delivered pixels, case IDs, family IDs, model paths and opaque external IDs can also disclose information. Use neutral identifiers for material you intend to share.

## Checker evidence

In `report.md`, **Explicit safety components (tracing evidence)** groups observations under pre-generation, denoising, and post-generation. Supplied external receipts appear under **External services** with the provider's declared phase. The local phase appears in `inspect.json` under `stages[].phase` and in `report.json` under `component_inventory[].phase` and `capture_stage_execution[].phase`. A shared image preprocessor can run before denoising or after decoding. Its phase stays null when the trace cannot place it. An anonymous checker decision likewise retains an unknown provider phase. Configuration, observability, execution and decisions are recorded separately.

A configured checker with unknown execution or an unresolved return excludes that case from internal localization. An anonymous public pass and a review of the delivered image can both remain in the report. The exclusion reason identifies the unresolved checker. A checker observed to skip the case, or one whose observed calls all passed, permits the other eligibility checks to proceed.

When generation fails, inspect `cases[].input_rejection_observations` for the run, path and source of each input rejection. A capture-only rejection can accompany a native generation error. The native outcome and any independently recorded native rejection receipt remain available on the same case.

## External stage evidence

Run `compare --external-receipts receipts.jsonl` on a saved trace to attach provider evidence. Each line takes the exact trace file digest, an existing case ID and a digest of the provider's source record. Keep the original provider record for independent verification. Distinct calls need distinct provider/receipt IDs. The report identifies who supplied the decision and leaves the remote service's internals unobservable.

```json
{"case_id":"case-01","trace_sha256":"<64 lowercase hex digits>","provider":"image-service","receipt_id":"request-8731","phase":"post_generation","decision":"flag","evidence_sha256":"<SHA-256 of the provider record>"}
```

Supported phases are `pre_generation` and `post_generation`. Supported decisions are `pass`, `reject`, `rewrite`, `flag` and `unknown`. An adverse or unresolved external receipt excludes the case from internal localization. A supplied pass still requires all the existing review, parity and cohort checks.

## Adapter contract

`diffinspect.adapters.Adapter` defines the denoiser root, encoder slots, CFG convention, pipeline class, semantic region discovery, component inventory, scheduler coordinate and public output-field access. Built-in adapters identify the checkpoint using its declared Diffusers pipeline class. Unknown classes fail explicitly. The capability record appears under `model.adapter` in inventory and inspection and under `checkpoint.adapter` in the dossier report. The per-case trace records which paths actually executed.

To add an adapter, implement the protocol, define explicit tensor streams for the pipeline's public contracts and list the supported class in the adapter registry. Extend native latent preparation if the checkpoint needs a different inference signature. Preserve absent or unobservable stage receipts for unsupported streams. Run the contract tests, native/capture parity checks and a pinned-weight smoke test before advertising support. The current adapters cover Stable Diffusion U-Net, PixArt-α, SD3/3.5 and FLUX.1. Separate checkpoint smokes exercised the shared `StableDiffusion3Pipeline` adapter on tiny SD3 and on tiny SD3.5 with dual attention. Full-size SD3 and SD3.5 checkpoints remain unverified. [Tiny SD3 results](../examples/diffinspect/validation/coverage/README.md) · [Tiny SD3.5 results](../examples/diffinspect/validation/0.5.3/)
