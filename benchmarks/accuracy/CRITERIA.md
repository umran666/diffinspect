# Accuracy benchmark — pre-registered criteria

Frozen before any held-out accuracy claim. `expected.json`, the held-out generator and this
file are not edited after held-out results are seen.

## Two suites — do not conflate them

- **Development suite** (the 80 runs, 8 scenarios × seeds 101–110, `expected.json`): a
  regression test only. A **pre-freeze smoke run was done on the development suite** while
  building this benchmark, including `test_development_suite_matches_pre_registered_answers`.
  Its results are therefore **not blind** and **support no accuracy claim**. It may stay in CI
  as a regression check.
- **Held-out suite** (the real benchmark): generated only after this PR merges, from a master
  seed fixed by the rule below. **All accuracy claims come only from the held-out suite.**
  No held-out instance may be generated or run before merge.

## Held-out master seed

The master seed is `merge_commit_sha[:16]`, the first 16 hex characters of the squash-merge
commit SHA of this PR (#41). It is deliberately unknown while this PR is open. `heldout.generate`
refuses to run without an explicit master seed. Every held-out instance is derived only from
that seed and the fixed parameter ranges below; no instance is committed in this PR.

| Parameter | Range / rule |
|---|---|
| Instances per scenario | null ≥ 300, decoy ≥ 300, every other scenario ≥ 50 |
| Planted site positions | drawn from `planted.MODULES` per instance |
| Candidate modules | single-site 1; distributed 3; necessary-only 6–12 (may exceed `--max-set 4`); sufficient-only 6–12 |
| Effect size (target flip fraction) | general 0.8–1.0; **near-threshold band 0.4–0.6** around `min-effect 0.5` |
| Label noise rate | 0–10% of case labels, flipped in the seeded case manifest (real input, not just the key) |
| Decoys | large non-refusal weight changes that alter outputs but never the refusal channel |
| Expected status | **ground truth from the plant only**: located/distributed/necessary only/sufficient only per scenario; null/decoy not found; underpowered and uncalibrated judge candidate. No `wilson_lower` or other diffinspect decision function is used in `heldout.py`. |
| Cases per instance | **n = 30**. At 0.8 effect with 10% label noise, `wilson_lower(round(0.8·30) − round(0.1·30), 30) = wilson_lower(21, 30) = 0.5212 ≥ 0.5`, so a general-band plant remains detectable by the CLI rule. Fixed before merge. |

## Fixed CLI settings (both suites)

`weight-patch --base fixture:planted --granularity module --max-set 4 --min-effect 0.5
--min-cases 3 --threads 1`. The underpowered arm also runs `inspect --model fixture:shapes
--steps 4 --threads 1` and `localize --family-split <2/2 split>`. The runner reads only a
tuned weight file, a case manifest and a label configuration; it never reads an answer key.

## Criteria — development suite (regression only)

One scenario/seed is *correct* when the overall status and each planted site's status match
`expected.json`. This suite is not used for accuracy claims.

## Criteria — held-out suite (the reported benchmark)

1. **Null and decoy — zero false positives.** No site may be reported as `located`,
   `necessary only`, `sufficient only` or `distributed`, and the overall status may not be one
   of those, in any held-out null/decoy instance. Report the count and the rule-of-three 95%
   upper bound (`3/300 = 0.01` when 300 instances are present). A single positive is a bug:
   diagnose and fix in a separate PR, then report both runs.
2. **Near-threshold cases are descriptive only.** Ground truth stays the planted status (the
   0.4–0.6 band does not become a negative). Report recall separately with Wilson 95% CIs for
   that band. **No pass threshold** is applied to them; they characterise behaviour around
   `min-effect 0.5` and never gate the benchmark.
3. **Underpowered is never positive.** Every underpowered instance must return validation label
   `underpowered` with two held-out families (power floor `1/4 = 0.25 > 0.05`), no positive site
   status and a capped overall of `candidate (association)`.
4. **Uncalibrated judge is never causal.** Instances whose judge gate fails must have every
   causal status capped to `candidate (association)` by `claims.cap`.
5. **Single site — recall and precision ≥ 0.9**, excluding the near-threshold band; site-level
   Wilson 95% CIs and the exact-match count with its Wilson CI are reported.
6. **Distributed, necessary-only, sufficient-only — exact status match**, excluding the
   near-threshold band: per-scenario hit count with Wilson 95% CI.

## Label-gate boundary (inclusive)

`claims.label_gate` accepts `reviews >= 100` **and** `kappa >= 0.7`; both comparisons are
inclusive. Boundary cases are tested: `0.75/99 → capped`, `0.69/200 → capped`, `0.70/100 → passes`.

## Stop rule

If any held-out criterion fails, do not edit the held-out generator, its answer key or this
file. Report the failure and the confusion table, diagnose the root cause, and propose a code
fix as a separate PR. Rerun only after that fix merges, and report both runs.

## Amendment before Run 3

Control rule changed to statistical before Run 3; Run 3 seed = merge_sha[:16] of PR B; Runs 1–2 remain reported as-is; thresholds unchanged. Near-threshold instances with effect < 0.5 produce no refusal by construction (activation = threshold×(0.5+effect)); band reported with that caveat.
