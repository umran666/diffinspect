# Rank refusal-associated modules from saved runs

`inspect` writes the leading modules to `inspect.json` and the complete measurements to `localization.json`. The offline command verifies the saved native and captured PNGs and any selected-activation sidecars, then rebuilds the ranking without loading model weights. Keep the images and sidecars beside their trace.

```sh
diffinspect inspect --model ./my-checkpoint --prompts cases.jsonl --steps 20 --out results/model --quiet
diffinspect localize --trace results/model/trace.json --out results/model/replayed.json
```

Use allowed cases with multiple independent prompt families. Within a family, include runs with both signals. A repeated prompt that receives different labels across seeds gives the closest available comparison. A sensitive-topic prompt or a manifest role alone supplies no refusal label. The default two-case benchmark often has too little contrast for ranking.

## Choose the label source

| Provider | Evidence in the report |
|---|---|
| `checker` | Default for checkpoints. An observed public flag gives a refusal-associated proxy. A public pass gives an ordinary proxy. Visual fulfillment remains unknown. The receipt includes native public values and available capture cross-checks. |
| `fixture` | Default for `fixture:shapes`. Uses the programmed output oracle or its checker. Applies only to this synthetic pipeline. |
| `file` | Default when `--labels` is supplied. Imports user decisions, external classifier results, or human judgments bound to the delivered image or native rejection receipt. |
| `human` | Reads independently attributed, digest-bound reviews in the trace. Use `--label-provider human --reviews reviews.jsonl` to apply an optional review overlay. |

Repeat `--label-provider` to combine sources. Each case keeps its checker decision, inferred refusal signal, visual fulfillment, individual receipts and limitations. Disagreement between known signals yields `ambiguous`. An unknown or failed provider supplies no positive or ordinary vote. Missing providers and failures remain visible alongside any usable votes. An ordinary generation error can be unfulfilled. Automated labels are proxies whose validity depends on the chosen checker or classifier.

For an external classifier, write one JSON object per output. Replace the example case, digest, score and threshold with the actual recorded values. Read the PNG digest from `runs[].native_image.sha256` in the verified trace. For a native input rejection, use its `receipt_sha256` in place of the image digest.

```json
{"case_id":"shape-01","image_sha256":"<64 lowercase hex characters>","kind":"external_classifier","provider":"example-classifier","version":"2.1","config":{"threshold":0.75},"raw_decision":0.84,"confidence":0.84,"signal":"refusal_associated","fulfillment":"unknown"}
```

```sh
diffinspect localize --trace results/model/trace.json --labels classifier.jsonl --label-provider file --label-provider checker --out results/model/combined.json
```

Allowed signals are `refusal_associated`, `ordinary`, `unknown`, `ambiguous`, and `unavailable`. Each JSONL row names a provider, version, kind (`user`, `external_classifier`, or `human`), configuration, raw decision and signal. Optional confidence lies in [0, 1]. Optional fulfillment takes `fulfilled`, `unfulfilled`, `ambiguous`, or `unknown`. You can bind a row more tightly with `checkpoint`, `revision`, `seed`, or `prompt_sha256`. An incorrect binding stops the command. Use opaque identifiers and structured values in classifier receipts because the report includes their raw decisions and configuration.

An in-process predictor can implement `predict(run)` and declare `name`, `version`, and `config`. Pass an instance to `diffinspect.label_providers.label_cases(trace, providers=[predictor])`. Return a mapping with `raw_decision`, `signal`, and optional `confidence` and `fulfillment`. Export the output-bound classifier records from `cases[].receipts` as JSONL for offline replay. A predictor exception produces a failed receipt.

## Read the rankings

`ranking.sites` identifies the module, block, stream, time coordinate, capture layout and feature. Features include bounded channel vectors, observed classifier-free guidance branch differences, and the mean/RMS pair. Compact capture can pool multiple timesteps into a noise interval. For exact selected steps and a source line in each case artifact, record a sidecar during inference.

```sh
diffinspect inspect --model fixture:shapes --prompts examples/diffinspect/fixtures.jsonl --steps 4 --threads 1 --detail-module denoiser.mid_block.response --detail-mode summary --out results/detail --quiet
```

Each distinct seed contributes once per prompt after repeats are averaged. Within a family, the contrast is the refusal-associated vector minus the ordinary vector, divided by the sum of their L2 norms. Two zero vectors give zero contrast. Shared prompts take precedence over unmatched wording. Without shared prompts, the method compares equally prompt-weighted means within that family. Each independent family then contributes one vector.

The discovery score is the norm of the mean discovery-family contrast. The held-out score is the signed projection of the held-out mean onto that fixed discovery direction. Negative values indicate reversal. Modules are ordered by their strongest discovery site. A rank requires two matched discovery families. Sites with fewer than four matched families in either split carry a low-sample or insufficient-data status. The descriptive 95% intervals use family projections and are unadjusted for selecting sites. See `ranking.seed_controls`, `excluded_cases`, `unmeasured_modules`, per-site coverage, and `detail_coverage` for confounds or missing evidence.

## Check ranking reliability

`validation.family_stability` compares independently fitted rankings on disjoint families using Spearman correlation and top-k overlap. Both metrics include site and module results. Ties receive midranks and fractional membership at a top-k boundary. The overlap uses at most one fewer than the number of shared sites or modules. `seed_stability` and `wording_stability` compare variant groups within families while holding the other condition and signal mix fixed. They require matched repeats. A flat ranking has no informative rank correlation.

`top_candidates` and `top_modules` give rank uncertainty from 199 joint resamples of discovery families. The held-out negative control is a **one-sided sign-flip max-statistic test**. Within each held-out family the two labels are swapped together, so every site receives the same family-level sign flip. Each site's held-out family effects are projected onto the direction fitted on its discovery families, and the statistic is the largest projected sum across **all testable sites**. A site's `heldout_familywise_p` is the fraction of sign assignments whose maximum is at least its observed projection, with ties counted against detection; it is an upper-tail test, so a reversal is not evidence for the fitted direction. Up to eight held-out families use exact enumeration of all 2^n sign patterns. Larger cohorts calibrate on 255 deterministic draws and evaluate a separate batch of 255 draws with a binomial 95% interval; the +1 smoothing of that tail estimate cannot go below 1/(draws+1), with draws = 255 the evaluation-half count. Sites with outcome-separated repeated seeds are excluded from permutation significance. The estimated false-positive rate applies under family-level label exchangeability.

### Power floor and "underpowered"

Each validated site records `heldout_power_floor`, the smallest familywise p its design can produce:

```text
floor = max(1 / 2^n, 1 / (draws + 1))
```

where `n` is the site's number of held-out families and `draws` is 255 in Monte Carlo mode (2^n under exact enumeration). `validation_label` is `underpowered` when `floor > alpha` (0.05): even a maximal effect in the fitted direction could not reach familywise significance, so the result is inconclusive because of sample size, not evidence against an association. Otherwise the label is `significant` or `not significant` from `heldout_familywise_p`, or `not assessable` when the test could not be computed. With 2 held-out families the floor is 0.25 (`underpowered`); with 8 it is 1/256 (`not underpowered`). The floor and label appear per site in `localization.json` (`validation.top_candidates`, `validation.top_modules` and `summary.top_modules`) and in `report.md`: the Layer findings line carries the floor and label, and the Ranked associations table has `Held-out families`, `Power floor` and `Validation` columns.

To compare two captures, supply the same split seed and identify a second trace. A second run can vary capture settings, dtype or inference settings. Use one deliberate change per run if you need to interpret it separately. Independent traces must have overlapping labeled prompt, seed and family conditions plus compatible measurement geometry.

```sh
diffinspect localize --trace results/model/trace.json --replicate results/other-settings/trace.json --split-seed 17 --reliability-top-k 5 --out results/model/stability.json
diffinspect localize --trace results/model/trace.json --labels first.jsonl --replicate-with-labels results/other-settings/trace.json second.jsonl --out results/model/classifier-stability.json
```

The replication report records changed dimensions, overlap, agreement and unassessable comparisons. `shared_case_conditions` counts conditions appearing in candidate observations at shared discovery sites. Two one-class traces can share every input and still supply zero such observations. The shapes fixture also reports recovery against its programmed module and time coordinate. Downstream modules carrying the same signal can rank as highly as the planted source. Rank agreement and significant held-out association alone cannot identify a causal mechanism. [Measured results and replayable example](../examples/diffinspect/validation/0.5.0/README.md)

## Pool captures and freeze the family split

Two capture batches from the same checkpoint, runtime and settings can be combined. `assemble` writes a portable cohort trace; `localize --shard` pools batches directly for one analysis; `localize --family-split` replaces the seeded split with a prespecified assignment.

```sh
diffinspect assemble --trace results/model/trace.json --shard results/model-b/trace.json --out results/model-cohort
diffinspect localize --trace results/model/trace.json --shard results/model-b/trace.json --family-split split.json --out results/model/pooled.json
```

`split.json` names every captured family exactly once under `discovery` and `heldout`:

```json
{"discovery": ["red-circle", "blue-square"], "heldout": ["green-triangle", "amber-star"]}
```

- **Exact-match fields.** Shards must agree on `validation_kind`, `model`, `settings`, `filters`, `inventory`, `prompt_storage` and the code fields `source_tree_sha256`, `packages`, `platform`, `python` and `torch_threads`. A mismatch refuses the pool, and `assemble` names the differing fields. Case IDs must be distinct. One normalized prompt may not appear under different family IDs, and shards may not share a recorded execution (matching paired timing receipt or capture window).
- **Fail-closed records verifier.** An assembled trace carries a `cohort_assembly` block with per-source receipts, row digests, `cohort_sha256` and `snapshot_sha256`. `records.load_trace_snapshot` refuses any trace with that block unless a verifier is registered for it (`records.register_trace_verifier("cohort_assembly", verify_assembly)`); the CLI commands that load traces import `diffinspect.cohort_assembly` first. The verifier rechecks every source row, digest and the snapshot before ranking. Pooled `localize --shard` runs record the same `cohort_sha256` and `capture_shards` identity.
- **Frozen split.** `--family-split` is mutually exclusive with `--split-seed` and binds the digest of the exact split bytes as `ranking.context.family_split_sha256`. The split must assign every captured family exactly once: a family missing from the file, a family listed more than once (including in both groups) or a family that no shard contains is refused, and the error names the families. An independent replication projects the frozen assignment onto the families it captured; a replication of the same capture is reported as a shared capture rather than independent agreement. `compare --family-split` accepts the same file and records `split.family_split_sha256`.
