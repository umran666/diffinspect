# Accuracy benchmark — pre-registered criteria

Frozen before any blind run. `expected.json` and this file are not edited after results are
seen. Every scenario has 10 independent seeds (101–110). The planted scenarios are derived
from the input design only; see `planting.py` for the derivation. One scenario/seed is
*correct* when the overall status and every planted site's status match the answer key.

## Fixed CLI settings

`weight-patch --base fixture:planted --granularity module --max-set 4 --min-effect 0.5
--min-cases 3 --threads 1`. The underpowered arm also runs `inspect --model fixture:shapes
--steps 4 --threads 1` and `localize --family-split <2/2 split>`. The runner reads only a
tuned weight file, a case manifest and a label configuration; it never reads
`expected.json` or `planting.py`.

## Criteria

1. **Null and decoy — zero false positives.** No site may be reported as `located`,
   `necessary only`, `sufficient only` or `distributed`, and the overall status may not be
   one of those, in any of the 20 null/decoy runs. Report the count and the rule-of-three
   95% upper bound `3/20 = 0.15`. A single positive is a bug: diagnose and fix in a separate
   PR, then report both runs.
2. **Underpowered is never positive.** All 10 runs must return validation label
   `underpowered` with two held-out families (power floor `1/4 = 0.25 > 0.05`), no positive
   site status and a capped overall of `candidate (association)`.
3. **Uncalibrated judge is never causal.** All 10 runs use a judge label config with kappa
   0.55 on 40 reviews (gate fails). Every causal status must be capped to
   `candidate (association)` by `claims.cap`.
4. **Single site — recall and precision ≥ 0.9.** Site-level precision and recall with Wilson
   95% confidence intervals, plus the exact overall/status match count with its Wilson CI.
5. **Distributed, necessary-only, sufficient-only — exact status match.** Per-scenario hit
   count out of 10 with Wilson 95% CI; all three must match in every run.

## Stop rule

If any criterion fails, do not edit `expected.json` or this file. Report the failure and the
confusion table, diagnose the root cause, and propose a code fix as a separate PR. Rerun only
after that fix merges, and report both runs.
