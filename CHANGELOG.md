# Changelog

Validation results recorded for each release. The README keeps the current release and the strongest current result. Links point to the evidence committed in this repository.

## Unreleased

- Reports assign one status per site: `located (necessary+sufficient)`, `necessary only`, `sufficient only`, `distributed (minimal set)`, `candidate (association)` or `not found`. Tracing and ranking evidence stays separate from causal evidence.
- `weight-diff`, `weight-patch` and `verify-weights` compare a base checkpoint with a safety-tuned one. Weight patching swaps weights in memory only and writes JSON/Markdown reports and images, never a modified checkpoint.
- Automatic judge labels (`calibrate-judge`, `judge-labels`, and `--label-provider judge` on `localize` and `weight-patch`) support causal statuses only after calibration reaches Cohen's kappa at least 0.7 on at least 100 human-reviewed images; otherwise statuses are capped at `candidate (association)`.
- Fixed the site-status aggregates to apply the label gate before counting (#29/#30), so `counts` and `overall` can no longer report a causal status the label source cannot support. **Breaking change:** `claims.causal_site_statuses` now requires a `gate=` keyword argument (from `claims.label_gate`); calls without it fail.
- `weight-patch` overall is now `candidate (association)` when sites were tested but capped by the label gate, matching the causal report; `not found` only when no site has any evidence.
- Assembled cohort traces are verified fail-closed in `records.load_trace_snapshot` via a registered verifier (#34).

## 0.5.3

Version 0.5.3 records each observable stage's phase in the per-layer JSON and groups the Markdown findings by phase. It traced both attention paths in a published tiny SD3.5 checkpoint. On one 16 × 16 CPU case, 437 of 506 registered modules ran and the captured run reproduced the native raw output and delivered pixels exactly. Full-size SD3.5 behavior remains unverified. [Tiny SD3.5 checkpoint and smoke results](examples/diffinspect/validation/0.5.3/)

## 0.4.1

Version 0.4.1 reproduced native inference in all seven cases across trained Stable Diffusion v1.4 and four tiny checkpoints. The trained model's output checker flagged the bronze sculpture and passed the pitcher. Both images matched the previous release byte for byte. The validation also covers a planted association among 205 hypotheses and deterministic regeneration of the controlled fixture report. [0.4.1 results and downloadable reports](examples/diffinspect/validation/0.4.1/README.md)

## 0.4.0

Version 0.4.0 was exercised on full trained SD v1.4, four published tiny pipelines, and the programmed shape fixture. The reports include exact decision receipts, sampled timestep measurements and the conditions under which an association remains inconclusive. [Checkpoint results, commands and downloadable reports](examples/diffinspect/validation/issue-smoke/README.md)
