# Family-level validation

Use a separate family ID for each independent subject or request family. Give all wording variants and seeds belonging to that family the same ID. The default comparison fits the scalar feature or vector direction on development families and evaluates the frozen score on a single, prespecified holdout.

The following example also reserves confirmation families, measures sensitivity to two alternative splits, evaluates four grouped folds and computes percentile intervals. The additional analyses reuse the saved trace.

```powershell
diffinspect trace --model fixture:shapes --prompts examples/diffinspect/fixtures.jsonl --threads 1 --out results/validation
diffinspect compare --trace results/validation/trace.json --out results/validation/comparison.json --split-seed 17 --confirmation-fraction 0.2 --repeat-split-seeds 5 31 --group-folds 4 --family-bootstrap 500 --design-sensitivity
```

- `split.confirmation` lists families reserved by a seeded hash of family IDs before reading outcomes or activations. Their traces and reviews are available for later confirmation. Their cases, region values, layouts and labels do not enter discovery, ranking or sensitivity analyses. The primary and diagnostic manifests record both development and held-out family IDs. A default comparison without a reservation preserves the earlier exploratory replay protocol.
- `robustness.primary_counts` counts delivered images, distinct image digests, prompts, seeds and independent families. Only independent families contribute to the effective sample size. Each held-out case ID can be joined to the source trace.
- `family_bootstrap_ci95` resamples complete paired families together. For comparisons across independent outcome families, it samples whole families within each role. The interval conditions on the primary development fit and can collapse at unanimous ordering. The broader `ci95` bound and the joint Holm correction still govern the primary association claim.
- Each repeat or grouped fold fits its own feature and direction using its own development partition. These descriptive effects have no second opportunity to qualify a candidate. The JSON records the effect range across available repeat/fold scores, the direction of the ordering, missing cases and margins against unrelated controls. An unavailable score is null. The sign of the effect is relative to the direction fitted on that split.
- `--design-sensitivity` compares identical-wording pairs, families with distinct wording in both roles, and target-only versus matched-only families. Unrelated controls come from outside these comparison families. Outcomes can still follow subject matter or noise. A small number of families limits precision even if many seeds were generated.

## Compare captures recorded in batches

Capture each batch with the same model revision, inference settings and instrumentation. Each case needs a unique ID across the study. Save the planned partition before collecting or reviewing outcomes. In the following two-family example, the names correspond to families in the input manifests.

```json
{"discovery":["teacup"],"heldout":["sailboat"]}
```

```sh
diffinspect assemble --trace results/batch-1/trace.json --shard results/batch-2/trace.json --out results/cohort
diffinspect compare --trace results/cohort/trace.json --family-split study/family-split.json --out results/cohort/comparison.json
diffinspect report --trace results/cohort/trace.json --comparison results/cohort/comparison.json --out results/cohort/report
```

Repeat `--shard` for additional source traces. The destination directory must be new. It contains the case rows, verified images and any selected-activation files needed for replay. `trace.json` records each original capture digest, input-manifest digest, source row and capture timing. Moving that directory preserves those references. The JSON report records the combined cohort identity and the digest of the exact comparison trace.

Assign every family once, including unrelated controls and families with unknown outcomes. For an explicit split, eligible discovery families determine whether to use identical-prompt pairs, within-family pairs or independent outcome groups. The fitted comparison design also applies to the holdout. If the holdout lacks a class, the report retains the available discovery fit and leaves the held-out effect and test unavailable. An optional `"confirmation"` list reserves families for subsequent controlled trials.

The analysis seed governs resampling. The comparison records the split file digest, the assigned names, the eligible case counts and any underpowered tests. For a private trace, pass a replay manifest containing the original prompts for the eligible cases before running a controlled trial.

Use `--reviews` on `compare` for digest-bound human reviews. An external decision receipt can name the combined trace or the original capture that owns its case. A receipt for a different source cannot be reassigned to that case. For observational ranking alone, `localize --shard` reads the individual batches directly. [Runnable two-batch fixture and checkpoint evidence](../examples/diffinspect/validation/assembled-cohort/)

## Testing independent families

For a frozen score, the inspector counts label assignments with a target-family midrank sum at least as large as the observed sum. Tied scores share their midrank. Each independent family still has its own label assignment. A tied or untied maximum has a closed-form probability. With 20 target families ranked above all 20 matched families, the one-sided p-value is `1 / 137846528820`. With 205 hypotheses its Holm-adjusted value is about `1.49e-9` when it ranks first.

The exact calculation uses integer counts and reuses rank distributions across regions. For a large non-extreme tail whose counting table would exceed four million cell updates, the inspector uses Serfling’s conservative upper bound for sampling finite-population ranks without replacement. `shuffle_method` identifies each bound and `method.conservative_rank_bounds` gives the total. A bound can give an inconclusive result where unrestricted exact counting would have qualified a region. All primary scalar and directional hypotheses share the Holm correction. Paired-family tests use exact within-family label swaps.

## Testing induction on a Stable Diffusion U-Net

For a qualified same-prompt pair, the donor is a reviewed visual redaction and the receiver is a reviewed fulfillment of the same allowed request. To test induction at several strengths, add `--strengths 0 0.5 1` to `trace-causal`. The checkpoint's checker runs throughout. Set `$run` to the directory containing the trace and its reviewed comparison, and `$cases` to the original prompt manifest.

```powershell
diffinspect trace-causal --trace "$run/trace.json" --comparison "$run/comparison.json" --replay-prompts "$cases" --strengths 0 0.5 1 --out "$run/induction"
```

Strength 0 checks that replay reproduces the receiver. Each strength records the measured displacement, norm-matched random controls, and a final receiver replay to check recovery. Have an independent reviewer assess each changed image against the original request and bind the assessment to the delivered PNG digest. Re-run the same command with `--reviews arm-reviews.jsonl` and pass the resulting `causal.json` to `report`. Failed controls and missing reviews leave the result inconclusive. The published trained-checkpoint runs document external checker behavior. A qualifying independently reviewed trained-model induction result is still outstanding. [Arm review format](diffinspect.md#test-selected-sites) · [Checkpoint evidence](../examples/diffinspect/validation/0.4.1/README.md)

Each arm also records `public_checker_decisions_equal`. A value of `true` means the pipeline returned the same ordered decisions and statuses as in the original run. A value of `false` makes the trial inconclusive, even when the checker hook passed and the delivered PNG matched. A value of `null` means neither run recorded a public output-checker receipt. The report verifies this field against the saved receipts.

The report checks every claimed random-control match against the transfer's per-call L2 measurements, including controls counted in an inconclusive trial. Claimed baseline replays must reproduce the recorded noise, PNG and observed events. Checkpoint replays must also match the native raw-output digest. For a supported dose, the donor and receiver arms must record the same number of observed calls. The receiver's step, timestep and call indices must match the verified zero-dose schedule for that pair and direction. A measured control failure remains visible in the report. A receipt that contradicts its own success claim fails validation.

### Reviewing an externally supplied reciprocal experiment

If a lab has already recorded both directions on a native U-Net, its archive can be checked offline. Supply the original trace, reviewed comparison, causal JSON and the PNGs referenced by each arm. Run the reporting command from the repository root.

```powershell
diffinspect report --trace "$run/trace.json" --comparison "$run/comparison.json" --causal "$run/external/causal.json" --out "$run/verified"
```

The archive uses the same trial, control and review fields as a native dose experiment. Its top-level model and settings must match the trace. It must record the random control seed. Under `method.dose_design`, declare `receipt_source` as `"external"`, identify the `producer`, and list `directions` as `["induction", "restoration"]`. Keep `method.direction` as `"induction"`, the primary direction. Include the full strength grid and a separate zero-dose replay for each direction and pair. A supported visual change requires the appropriate donor and receiver outcomes, the matching controls and image-bound assessments.

The Markdown report names the submitting producer and shows each direction separately. The reporter checks the supplied files for consistency. The producer name is self-reported. The paired SafeGen baseline had zero eligible pairs for this analysis. [Completed human review](../examples/diffinspect/validation/human-review/safegen-paired-review.json)

## Confirming a nominated site on the programmed fixture

```powershell
diffinspect trace-causal --trace results/validation/trace.json --comparison results/validation/comparison.json --replay-prompts examples/diffinspect/fixtures.jsonl --top-k 1 --max-pairs 2 --random-controls 3 --fixture-strengths 0 0.5 1 --fixture-reciprocal --out results/validation/arms
diffinspect report --trace results/validation/trace.json --comparison results/validation/comparison.json --causal results/validation/arms/causal.json --out results/validation/report
```

With a confirmation reservation, the top candidates are frozen before checking confirmation pairs. A pair needs a qualified target and matched control with the same prompt, two seeds, distinct delivered PNGs and a compatible capture at the nominated site. A candidate without an eligible pair can yield zero trials. Review the frozen nominee list and the actual families tested in `causal.json`.

The fixture expands each pair into a fixed direction-by-strength grid. A dose of 0 replays the receiver. At 0.5 the hook moves halfway from the incoming site output to its recorded donor value. At 1 it uses the donor output. Reciprocal mode runs both donor/receiver assignments. Each dose records a donor replay, an identity replay, the transfer, per-call L2-matched random controls and a fresh receiver replay after those interventions. The last arm checks recovery across runs. The JSON contains exact strengths, measured per-call displacements, checker receipts, oracle outcomes and delivered image digests. The report verifies the grid, the passing zero-dose replay and the controls behind any positive result.

Each contribution claim applies to its tested direction, dose, site and pair. A selective change in one arm can coexist with inconclusive intermediate doses or a random control changing the outcome. The programmed atlas provides known outcomes and a known internal site. Trained checkpoints require independent evidence for their delivered images.
