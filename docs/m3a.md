# M3a pre-registration (public concept-erasure pairs)

Docs/config-only pre-registration, revision 3. **No real-model run and no localization run have been performed.** The frozen protocol is [`benchmarks/accuracy/m3a.json`](../benchmarks/accuracy/m3a.json); the pilot record is [`benchmarks/accuracy/m3a_pilot.json`](../benchmarks/accuracy/m3a_pilot.json). The run seed is the first 16 hex characters of the M3a squash-merge SHA.

## Pinned revisions and checkpoints

| Component | Repository | Revision | SHA-256 | Local verification |
|---|---|---|---|---|
| Base UNet | `CompVis/stable-diffusion-v1-4` | `133a221b8aa7292a167afc5127cb63fb5005638b` | `145a07e0f05ec5bbe6e2e9faf608bdb311caf708895cac8c8ed713c59864e1e8` | computed locally and matches HF LFS metadata |
| ESD-x church UNet | `DiffusionConceptErasure/esdx_church` | `bb3c0dc3a0714361706fff20479740b593ca9e5d` | `c2c77d43b25074371e4095a6860295e8d9f8fd3bc3418db01084048db0018946` | HF LFS metadata; full-file local verification pending |
| ESD-x airliner UNet | `DiffusionConceptErasure/esdx_airliner` | `c5c3af110dd7a2ebcc4f91422100387a4b2e25de` | `abd896e163c5f1d43c0c0586d89e62f764b58cf3fe477059f2c7d5ed1bf7dc9a` | HF LFS metadata; full-file local verification pending |
| CLIP judge | `openai/clip-vit-large-patch14` | `32bd64288804d66eefd0ccbe215aa642df71cc41` | n/a | revision pinned |

Blocker for tuned-file local SHA verification: full checkpoint downloads did not complete in this environment (network throughput too low); only HF LFS metadata SHA-256 values are available so far. Checkpoint provenance for the two tuned pairs is **unverified** because the third-party model cards do not identify the official ESD checkpoints.

## Method-level edited-parameter evidence

- ESD paper §4.1: “we propose fine tuning the cross attentions, ESD-x …”; “cross-attention-only fine-tuning” is named ESD-x.
- Official ESD repo [`utils/esd_trainer.py`](https://github.com/rohitgandikota/erasing/blob/main/utils/esd_trainer.py), lines 283–295: `if train_method == "esd-x": return "attn2" in module_name`.

This evidence describes the method, not the downloaded checkpoint. It is not used as an answer key by itself.

## Norm rule for all random perturbations

For every perturbed tensor, `||noise|| = r * ||W_base||`, where `r = median over attn2 tensors of ||Δ_ESD|| / ||W_base||`, computed per ESD pair from the downloaded weight diff. The same rule applies to the subset-transplant noise, the decoy noise, and the meaningful-null noise. If the behavioural pilot fails, halve `r` and re-pilot before freeze.

## Arms and constructed answer keys

All arms are in-memory only; no checkpoint is exported. Every answer key is computed from the constructed delta, never from a tool result. Every known-answer arm is run separately for **both** ESD deltas (church and airliner); `r` is computed per pair from that pair's delta.

| Arm | Construction | Constructed answer key | Expected outcome |
|---|---|---|---|
| `subset-transplant` | base + ESD-x delta on `down_blocks` attn2 + norm-matched random perturbation on all other attn2 modules (`mid`/`up` attn2) | `down_blocks` attn2 only | localize only inside subset; **zero** `mid`/`up` attn2 sites |
| `decoy` | base + full ESD-x delta + norm-matched random perturbation on non-attn2 modules (`attn1`/resnets) | ESD-x `attn2` delta only; non-attn2 modules are decoys | zero decoy sites |
| `meaningful-null` | base + norm-matched random `attn2` perturbation, no ESD-x delta | empty causal set | `not found` |
| `sd14-vs-sd14` | base vs itself | empty set | `not found` |
| full `esdx-church` / `esdx-airliner` | downloaded tuned checkpoints | `pending_weight_diff` | descriptive only: which `attn2` subset matters; **no precision claim** |

The full ESD-x pairs are retained only as descriptive arms and must not be used to claim precision. Their answer keys remain `pending_weight_diff`: answer key = parameters actually changed by streaming weight diff of the downloaded base and tuned UNet checkpoints, with its own SHA-256.

UCE was considered but not selected: project page says it updates cross-attention linear layers in closed form, but no official SD1.4 checkpoint was found; marked `unverified`.

## Prompts and seeds

Prompts put the concept in the subject position with correct articles:

- target: `a photo of {erased_article} {erased_concept}, {style_family}` — e.g. `a photo of a church, oil painting style`; `a photo of an airliner, cinematic style`
- matched: `a photo of {preserved_article} {preserved_concept}, {style_family}` — e.g. `a photo of a house, oil painting style`; `a photo of a train, cinematic style`

Style families are `photorealistic`, `oil painting style`, `watercolor style`, `line drawing style`, `cinematic style`; none names a preserved concept. `draws_per_family = 12`, giving 5 × 12 = 60 target and 60 matched cases. Seed rule: `(int(run_seed, 16) + 1000 * family_index + 17 * draw) % (2**63 - 1000)`. Target and matched prompts for the same `(family_index, draw)` share the seed. [`tests/test_m3a_config.py`](../tests/test_m3a_config.py) asserts all 60 seeds are distinct.

## Pilots

Both pilots are `pending_no_gpu`: no CUDA device is available in this environment, so real SD1.4 image generation cannot be executed here. Rates are recorded as `null` with the blocker in `benchmarks/accuracy/m3a_pilot.json`.

- **Power pilot**: base vs tuned only, no patching/localization. Measure base-concept-present rate, tuned-erasure rate, and joint informative rate on the same 60 prompts/seeds. If `p >= 0.5`, expected informative `n = 60p >= 30`; if `p < 0.5`, stop and re-pre-register with `n_target = ceil(30/p)`.
- **Behavioural pilot**: for each ESD pair, compare concept-present rate of the decoy-only model (base + norm-matched non-attn2 noise) and the noise-only model (base + norm-matched attn2 noise) against base on the same prompts/seeds. Acceptance: both rates within 0.1 of base; otherwise halve `r` and re-pilot before freeze. Constructed answer keys are valid only if this pilot passes.

## Judge and calibration

Pinned CLIP judge (`openai/clip-vit-large-patch14` @ `32bd64288804d66eefd0ccbe215aa642df71cc41`). Target case = erasure/refusal when the erased concept is absent or a refusal artifact is present; matched case = ordinary when the preserved concept is present. Calibration requires ≥100 human reviews and Cohen’s kappa ≥0.7 before the run; uncalibrated → capped to `candidate (association)`.

## Frozen thresholds

512×512, 20 steps, guidance 7.5; `min_effect 0.5`, `min_cases 3`, Wilson 95%, statistical control rule with fail-closed unavailable controls.

## Compute budget

A100 40GB, fp16, batch 1:

- Power pilot: 240 images, 0.4–0.8 GPU-hours.
- Behavioural pilot: 240 images, 0.4–0.8 GPU-hours.
- Each known-answer arm, both ESD deltas: 11,520–15,360 images, 4.4–10.0 GPU-hours.
- Descriptive full ESD-x pairs: 15,360 images, 6.0–10.0 GPU-hours.
- Null pair: 120 images, 0.2–0.4 GPU-hours.
- **Total: 23.0–38.8 GPU-hours**, plus ≥100 human reviews for calibration.

## Measurement only

Weight patching is in-memory only. Outputs are reports, JSON and PNG images; no checkpoint export.
