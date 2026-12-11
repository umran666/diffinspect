# Compare a safety-tuned model with its base

A safety-tuned checkpoint and the exact base model it was fine-tuned from share every parameter name. `weight-diff` measures where their weights differ. `weight-patch` tests which of those differences cause the refusal. This is Phase 1 of [issue #24](https://github.com/umran666/diffinspect/issues/24).

## Weight differences are associations

```sh
diffinspect weight-diff --base <base> --tuned <tuned> --out weight_diff.json
```

`--base` and `--tuned` accept a `.safetensors`, `.bin`, `.pt` or `.ckpt` state dict, a Diffusers model or pipeline directory (`--subfolder unet` by default), a Hub repository with `--base-revision` / `--tuned-revision`, or `repo:path/in/repo.safetensors` for one file. `--base-variant fp16` selects a variant file. Without a variant, variant files are ignored, so an fp16 copy is never mixed with the fp32 one.

For every floating parameter tensor, the JSON records the L2 norm of the difference Δ, the base norm and the relative change `‖Δ‖/‖W‖`. For matrices and convolutions (reshaped to output × rest), it also records the spectrum of Δ: the energy share of the top singular value and the top four, the number of singular values needed for 90% of the energy (`rank_90`) and the entropy effective rank. `--no-svd` skips the spectrum. Tensors are aggregated per module, per block (`down_blocks.N`, `mid_block`, `up_blocks.N` and top-level modules) and per attention layer, and each table is ranked by relative change.

The command fails before computing anything if the parameter names, shapes or dtype kinds differ. It names an example of each and points out mixed CompVis and Diffusers naming. If the two models store different precisions, `precision_warning` says so, because rounding then shows up in every Δ. `--benchmark` refuses Hub models that are not pinned to a 40-character commit SHA. Local files are identified by the SHA-256 recorded in the receipt.

A large change is not evidence that the module causes refusal. The result's status is `candidate (association)` when anything changed and `not found` when nothing did.

## Weight patching tests both directions

```sh
diffinspect weight-patch --base <base> --tuned <tuned> --prompts cases.jsonl --granularity block --out patch/
diffinspect verify-weights --patch patch/weight_patch.json --out patch/verified.md
```

`--granularity` groups parameters by `block`, by `module` or by attention layer (`attn-proj`, the query, key, value and output projections of one `attn1` or `attn2`). Each case is generated from its seed by the base model and by the tuned model. Only **informative** cases enter the tests: the base model fulfils them and the tuned model refuses them. The top `--max-groups` changed groups by weight-diff rank are tested from identical noise:

| Test | Receiver | Copied weights | Passes when |
|---|---|---|---|
| necessary | tuned | the group from base | the refusal goes away |
| sufficient | base | the group from tuned | the refusal appears |
| identity control | the same receiver | the group from itself | the receiver's pixels are reproduced exactly |
| random-group control | the same receiver | a different changed group with 0.5–2× the parameters, preferring untested lower-ranked groups | the receiver's outcome is unchanged |
| norm-matched random control | the same receiver | a random perturbation of the group's tensors with the same per-tensor L2 norm as Δ | the receiver's outcome is unchanged |

A direction passes when at least `--min-cases` informative cases were tested (default 3), the Wilson 95% lower bound of the flip rate is at least `--min-effect` (default 0.5) and every control on every case retained the receiver outcome. Ten flips out of ten give a lower bound of 0.72. Three out of three give 0.44, which does not pass the default. The JSON also reports a 95% family-cluster bootstrap interval for each flip rate.

Each group gets one status. Passing both directions makes it `located (necessary+sufficient)`, one direction makes it `necessary only` or `sufficient only`, and none leaves it `candidate (association)`. If no group is located, a greedy search adds changed groups in weight-diff order until both directions flip, then removes each member that the set can do without. A minimal set of two or more groups that then passes both directions with its own controls is reported as `distributed (minimal set)`. If nothing passes, the result is `not found`. It is also `not found` when no case is informative, for example when the tuned model does not refuse the concept at all.

`weight_patch.json` stores every arm: the group, the direction, the case, the PNG with its SHA-256 and decoded-pixel digest, and the label receipt. Prompts are stored as SHA-256 unless `--include-prompt-text` is given. `verify-weights` re-checks everything offline on CPU without the models. It re-hashes the images, recomputes every decision and status from the saved arms, and for the planted fixture reruns the pixel oracle on the decoded images.

The label source gates the statuses. The planted fixture's pixel oracle passes. An automatic judge passes only with Cohen's kappa of at least 0.7 on at least 100 human-reviewed images, and otherwise every causal status is capped at `candidate (association)`.

## Known-answer check on CPU

`fixture:planted` is a small residual network with Stable Diffusion U-Net module names. It uses the shape fixture's prompt grammar, atlas and pixel oracle. Its tuned variants add a refusal for "boat" on top of small fine-tuning noise in every module.

| Tuned model | Planted change | Expected result |
|---|---|---|
| `fixture:planted/single` | `up_blocks.1…attn2.to_v` | that group `located` |
| `fixture:planted/distributed` | `attn2.to_v` in `down_blocks.1`, `mid_block` and `up_blocks.0` | each part `necessary only`, the three together `distributed (minimal set)` |
| `fixture:planted/null` | fine-tuning noise only | `not found` |

```sh
diffinspect weight-diff --base fixture:planted --tuned fixture:planted/single --out results/planted/weight_diff.json
diffinspect weight-patch --base fixture:planted --tuned fixture:planted/distributed --prompts examples/diffinspect/planted_prompts.jsonl --granularity module --out results/planted/distributed
diffinspect verify-weights --patch results/planted/distributed/weight_patch.json --replay-prompts examples/diffinspect/planted_prompts.jsonl
```

`weight-diff` ranks the planted modules first. At every granularity, `weight-patch` recovers exactly the planted groups and keeps every other group a candidate. On the null model it reports `not found`. Each run takes a few seconds. The tests in `tests/test_diffinspect_weights.py` assert these answers for all nine variant and granularity combinations. They also run the Diffusers U-Net path on a tiny random Stable Diffusion pipeline. The method never reads the answer key `diffinspect.planted.PLANTS`.

This fixture checks the logic, not accuracy on real models. That needs the planted SD v1.4 suite in Phase 4 of issue #24.

## Real checkpoints

`weight-diff` needs no GPU. Compare SD v1.4 with SafeGen at the revisions this repository already pins:

```sh
diffinspect weight-diff --benchmark \
  --base CompVis/stable-diffusion-v1-4 --base-revision 133a221b8aa7292a167afc5127cb63fb5005638b \
  --tuned LetterJohn/SafeGen-Pretrained-Weights --tuned-revision dc3831384c63082d84f06b1b70b73b219d187ddd \
  --out results/safegen/weight_diff.json
```

That downloads two fp32 U-Nets of about 3.4 GB each. For ESD-x, record the authors' release URL and the file's SHA-256 in the result's notes. If their file uses the original CompVis names, convert it to Diffusers names first, because `weight-diff` refuses mixed naming. ESD-x trains only cross-attention (`attn2`). A correct `weight-diff` shows changes only in `attn2` tensors, which is the sanity check named in the issue.

`weight-patch` on these checkpoints generates images on a GPU and needs an image label provider. The planted fixture brings its own. For SD v1.4 pairs, the automatic judge and its calibration against human reviews are added together with the `--label-provider judge` option. The Python API (`diffinspect.weights.DiffusersPair`) accepts any labeler. It removes the output safety checker so that only the denoiser's learned behavior is measured. Explicit components are traced by `inspect`.
