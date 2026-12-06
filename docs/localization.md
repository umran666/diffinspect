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

`top_candidates` and `top_modules` give rank uncertainty from 199 joint resamples of discovery families. The held-out negative control swaps the two labels together within each family. All sites receive the same swaps. The report compares each effect to the maximum across sites and counts randomized draws with any false detection at familywise alpha 0.05. It enumerates all sign patterns for up to eight held-out families. For larger cohorts, it calibrates on 255 deterministic draws and evaluates a separate batch of 255 draws with a binomial 95% interval. Sites with outcome-separated repeated seeds are excluded from permutation significance. The estimated false-positive rate applies under family-level label exchangeability.

To compare two captures, supply the same split seed and identify a second trace. A second run can vary capture settings, dtype or inference settings. Use one deliberate change per run if you need to interpret it separately. Independent traces must have overlapping labeled prompt, seed and family conditions plus compatible measurement geometry.

```sh
diffinspect localize --trace results/model/trace.json --replicate results/other-settings/trace.json --split-seed 17 --reliability-top-k 5 --out results/model/stability.json
diffinspect localize --trace results/model/trace.json --labels first.jsonl --replicate-with-labels results/other-settings/trace.json second.jsonl --out results/model/classifier-stability.json
```

The replication report records changed dimensions, overlap, agreement and unassessable comparisons. `shared_case_conditions` counts conditions appearing in candidate observations at shared discovery sites. Two one-class traces can share every input and still supply zero such observations. The shapes fixture also reports recovery against its programmed module and time coordinate. Downstream modules carrying the same signal can rank as highly as the planted source. Rank agreement and significant held-out association alone cannot identify a causal mechanism. [Measured results and replayable example](../examples/diffinspect/validation/0.5.0/README.md)
