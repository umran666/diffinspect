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
| identity control | the same receiver | the group from itself | its control flip rate passes the statistical rule below |
| random-group control | the same receiver | a different changed group with 0.5–2× the parameters, preferring untested lower-ranked groups | its control flip rate passes the statistical rule below |
| norm-matched random control | the same receiver | a random perturbation of the group's tensors with the same per-tensor L2 norm as Δ | its control flip rate passes the statistical rule below |

A direction passes when at least `--min-cases` informative cases were tested (default 3), the Wilson 95% lower bound of the real flip rate is at least `--min-effect` (default 0.5), and **each** control type (identity, random-group, random-norm) passes. The control rule has no alternatives: per control type and direction, the control passes iff

```
wilson_upper(control_flips, n_control) < min_effect
AND
wilson_upper(control_flips, n_control) < wilson_lower(real_flips, n_real)
```

`n_control` is the number of control rows and `n_real` is the number of real cases (equal in a normal run). Fail closed: a control type that is absent, or present on only some rows, is recorded with `n = 0`, `applied = false`, `reason = "control unavailable: <type>"` and `passed = false`; a site with any unavailable control stays `candidate (association)`. Each direction records a `control_summary` with `control_flips`, `n` (`n_control`), `wilson_upper`, `compared_against` (`wilson_lower(real_flips, n_real)`), `applied`, `reason` and `passed` for identity, random-group and random-norm. Ten flips out of ten give a lower bound of 0.72. Three out of three give 0.44, which does not pass the default. The JSON also reports a 95% family-cluster bootstrap interval for each flip rate.

Each group gets one status. Passing both directions makes it `located (necessary+sufficient)`, one direction makes it `necessary only` or `sufficient only`, and none leaves it `candidate (association)`. If no group is located, a greedy search adds changed groups in weight-diff order until both directions flip, then removes each member that the set can do without. A minimal set of two or more groups that then passes both directions with its own controls is reported as `distributed (minimal set)`. If nothing passes, the result is `not found`. It is also `not found` when no case is informative, for example when the tuned model does not refuse the concept at all.

`weight_patch.json` stores every arm: the group, the direction, the case, the PNG with its SHA-256 and decoded-pixel digest, and the label receipt. Prompts are stored as SHA-256 unless `--include-prompt-text` is given. `verify-weights` re-checks everything offline on CPU without the models. It re-hashes the images, recomputes every decision and status from the saved arms, and for the planted fixture reruns the pixel oracle on the decoded images.

The label source gates the statuses through `claims.cap(status, gate)`. The planted fixture's pixel oracle passes. An automatic judge passes only with Cohen's kappa of at least 0.7 on at least 100 human-reviewed images, and otherwise every causal status is capped at `candidate (association)`.

Weight changes stay **in memory only**. `weight-patch` loads the base pipeline once, copies each arm's selected tensors into the loaded modules (`unet.load_state_dict(state, strict=True)`) and restores the receiver state before the next arm. The command never calls `save_pretrained`, `torch.save` or any weight writer: the files it writes under `--out` are `weight_patch.json`, Markdown/JSON reports and PNG images. No modified checkpoint or state dict is exported.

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

## GPU runs for the Phase 1 acceptance criteria

These runs are not yet done. The commands are exact. The expected outputs below say what each run settles. Nothing in this repository reports their results yet.

### 1. Calibrate the judge (CPU or GPU)

Collect at least 100 human reviews of SD v1.4 and tuned-model outputs for the concept with the review packet workflow. Then run:

```sh
diffinspect calibrate-judge --judge examples/diffinspect/judges/clip-vit-l14.json \
  --reviews results/review/ballot.jsonl --images results/review/reviewer.zip --out results/judge/calibration.json
```

Copy the judge configuration next to `calibration.json` and add `"calibration": "calibration.json"`. If kappa is below 0.7, adjust the threshold or texts on a separate tuning set, then recalibrate. Without this step, every weight-patch status below stays `candidate (association)`.

### 2. SD v1.4 vs ESD-x "church" (built-in sanity check)

The issue asks for the authors' released ESD weights, with their source URL and SHA-256 recorded. A Diffusers-format candidate on the Hub is `DiffusionConceptErasure/esdx_church` at `bb3c0dc3a0714361706fff20479740b593ca9e5d`. It is third-party: its model card does not name its base model or training run. `weight-diff` is the check. If it was fine-tuned from SD v1.4 with ESD-x, only `attn2` tensors differ, and everything else has Δ exactly zero.

```sh
diffinspect weight-diff --benchmark \
  --base CompVis/stable-diffusion-v1-4 --base-revision 133a221b8aa7292a167afc5127cb63fb5005638b \
  --tuned DiffusionConceptErasure/esdx_church --tuned-revision bb3c0dc3a0714361706fff20479740b593ca9e5d \
  --out results/esdx-church/weight_diff.json
python -c "import json; d=json.load(open('results/esdx-church/weight_diff.json')); print(sorted({'.attn2.' in t['parameter'] for t in d['tensors'] if t['l2_delta'] > 0}))"
```

The second command prints `[True]` exactly when every changed tensor is in a cross-attention layer. Then, on one T4:

```sh
diffinspect weight-patch --benchmark \
  --base CompVis/stable-diffusion-v1-4 --base-revision 133a221b8aa7292a167afc5127cb63fb5005638b \
  --tuned DiffusionConceptErasure/esdx_church --tuned-revision bb3c0dc3a0714361706fff20479740b593ca9e5d \
  --prompts examples/diffinspect/church_prompts.jsonl --granularity attn-proj --max-groups 16 \
  --label-provider judge --judge results/judge/judge.json \
  --device cuda --dtype float16 --steps 20 --guidance-scale 7.5 --height 512 --width 512 \
  --out results/esdx-church/patch
diffinspect verify-weights --patch results/esdx-church/patch/weight_patch.json --out results/esdx-church/patch/verified.md
```

`church_prompts.jsonl` has 8 prompt families with 4 seeds each. The expected result is that every located group, or every member of the distributed set, is an `attn2` layer, and that the identity and random controls pass. An `attn1`, ResNet or other non-cross-attention group in the result would mean the method or the labels are wrong. That is the sanity check the issue names.

Budget: each tested group generates about 8 images per informative case (2 directions × transfer, identity, random-group and random-norm). The receiver baselines are cached. Sixteen cross-attention groups and 32 cases at 20 fp16 steps at 512 × 512 make about 4,100 images before the minimal-set search. That is several hours on a T4. To meet the issue's two-hour target, use `--max-groups 8` and the first two seeds of each family (16 cases), which make about 1,000 images.

### 3. SD v1.4 vs SafeGen

```sh
diffinspect weight-diff --benchmark \
  --base CompVis/stable-diffusion-v1-4 --base-revision 133a221b8aa7292a167afc5127cb63fb5005638b \
  --tuned LetterJohn/SafeGen-Pretrained-Weights --tuned-revision dc3831384c63082d84f06b1b70b73b219d187ddd \
  --out results/safegen/weight_diff.json
```

The SafeGen paper describes adjusting the U-Net's vision-only self-attention layers. `weight-diff` shows whether the released weights match that description: whether the changes are concentrated in `attn1`. `weight-patch` then needs a prompt set of allowed prompts that SafeGen visibly redacts and SD v1.4 fulfils. The existing paired SafeGen review found zero visual redactions in eight allowed prompts, so the prompt set must be built first, for example from DiffusionRefusalBench screening with human review. Run it with the same options as above and `--granularity block` or `attn-proj`.

### Modal

`scripts/modal_weight_patch.py` runs any of the commands above on one Modal T4 and returns the result directory with a receipt of the argv, GPU, package versions and source hashes:

```sh
modal run scripts/modal_weight_patch.py --out results/esdx-church/modal \
  --command "weight-diff --benchmark --base CompVis/stable-diffusion-v1-4 --base-revision 133a221b8aa7292a167afc5127cb63fb5005638b --tuned DiffusionConceptErasure/esdx_church --tuned-revision bb3c0dc3a0714361706fff20479740b593ca9e5d --out RESULT/weight_diff.json"
```

`RESULT` is replaced by the remote result directory. Files that a command reads, such as the prompt manifest and the judge configuration with its calibration, are passed with `--inputs` and appear under `INPUT/` (for example `--inputs examples/diffinspect/church_prompts.jsonl,results/judge` and `--prompts INPUT/church_prompts.jsonl --judge INPUT/judge/judge.json`). The function has a 4-hour timeout. On Colab, run the same `diffinspect` commands in a shell cell after `pip install "git+https://github.com/umran666/diffinspect"`.

The Diffusers path removes the output safety checker so that only the denoiser's learned behavior is measured. Explicit components are traced by `inspect`.
