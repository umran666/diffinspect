# M3a pre-registration (public concept-erasure pairs)

Docs/config/tests-only pre-registration, revision 4. **No real-model run and no localization run have been performed.** The frozen protocol is [`benchmarks/accuracy/m3a.json`](../benchmarks/accuracy/m3a.json); the pilot record is [`benchmarks/accuracy/m3a_pilot.json`](../benchmarks/accuracy/m3a_pilot.json). SD1.4 UNet structure used for module checks is [`benchmarks/accuracy/sd14_unet_config.json`](../benchmarks/accuracy/sd14_unet_config.json).

M3a is **church only**. Airliner is moved to `deferred_replication` and will not run in M3a.

## Seeds and follow-up PR rule

- Fixed literal pilot seed: `731992` (distinct from `run_seed`).
- Fixed literal decoy-choice seed: `915733`.
- Final `r` and all pilot results must be recorded in a **follow-up PR before localization**. `run_seed` for localization is that follow-up PR's `merge_sha[:16]`.

## Pinned revisions and checkpoints

| Component | Repository | Revision | SHA-256 | Local verification |
|---|---|---|---|---|
| Base UNet | `CompVis/stable-diffusion-v1-4` | `133a221b8aa7292a167afc5127cb63fb5005638b` | `145a07e0f05ec5bbe6e2e9faf608bdb311caf708895cac8c8ed713c59864e1e8` | computed locally and matches HF LFS metadata |
| ESD-x church UNet | `DiffusionConceptErasure/esdx_church` | `bb3c0dc3a0714361706fff20479740b593ca9e5d` | `c2c77d43b25074371e4095a6860295e8d9f8fd3bc3418db01084048db0018946` | HF LFS metadata; full-file local verification pending |
| Deferred airliner UNet | `DiffusionConceptErasure/esdx_airliner` | `c5c3af110dd7a2ebcc4f91422100387a4b2e25de` | `abd896e163c5f1d43c0c0586d89e62f764b58cf3fe477059f2c7d5ed1bf7dc9a` | deferred replication |
| CLIP judge | `openai/clip-vit-large-patch14` | `32bd64288804d66eefd0ccbe215aa642df71cc41` | n/a | revision pinned |

Blocker for church tuned-file local SHA verification: full checkpoint downloads did not complete in this environment; only HF LFS metadata SHA-256 is available. Checkpoint provenance is **unverified** because the third-party model card does not identify the official ESD checkpoint.

## Method-level edited-parameter evidence

- ESD paper §4.1: “we propose fine tuning the cross attentions, ESD-x …”; “cross-attention-only fine-tuning” is named ESD-x.
- Official ESD repo [`utils/esd_trainer.py`](https://github.com/rohitgandikota/erasing/blob/main/utils/esd_trainer.py), lines 283–295: `if train_method == "esd-x": return "attn2" in module_name`.

This describes the method, not the downloaded checkpoint, and is not an answer key by itself.

## Norm rule for all random perturbations

For every perturbed tensor, `||noise|| = r * ||W_base||`, where `r = median over attn2 tensors of ||Δ_ESD|| / ||W_base||`, computed from the church ESD-x delta and SD1.4 base. The same rule applies to subset-transplant noise, decoy noise, and meaningful-null noise. If the behavioural pilot fails, halve `r` and re-pilot before freeze. Final `r` is recorded in the follow-up PR.

## Scanned sites and known-answer arms

All arms use church ESD-x and are in-memory only. Every answer key is computed from the constructed delta, never from a tool result.

| Arm | Construction | Scanned sites (`scanned_sites`) | Constructed answer key | Expected outcome |
|---|---|---:|---|---|
| `subset-transplant` | base + church ESD-x delta on `down_blocks` attn2 + norm-matched noise on all other attn2 (`mid`/`up`) | all 16 attn2 | `down_blocks` attn2 only | localize only inside subset; zero `mid`/`up` attn2 sites |
| `decoy` | base + church full ESD-x delta + norm-matched noise on exactly the 16 decoys (8 `attn1` + 8 resnets) | 16 attn2 + 16 decoys = 32 | church ESD-x `attn2` delta only | zero decoy sites; zero sites outside answer key |
| `meaningful-null` | base + norm-matched noise on all 16 attn2, no church delta | all 16 attn2 | empty set | `not found` |
| `sd14-vs-sd14` | base vs itself | 16 attn2 | empty set | `not found` |
| descriptive `esdx-church` | downloaded church checkpoint | all 16 attn2 | `pending_weight_diff` | descriptive only: which `attn2` subset matters; **no precision claim** |

The 16 decoys are chosen from SD1.4 UNet groups by fixed literal seed `915733`. Perturbation and scanning use **exactly those 16 decoys**; decoys are never inferred from a result. [`tests/test_m3a_config.py`](../tests/test_m3a_config.py) verifies that every perturbed module is in `scanned_sites` and that every name exists in the SD1.4 UNet configuration.

Full descriptive `esdx-church` is descriptive only and makes no precision claim; its answer key remains `pending_weight_diff` from streaming weight diff of the downloaded checkpoints.

## Prompts and seeds

Prompts put the concept in the subject position with correct articles:

- target: `a photo of a church, {style_family}`
- matched: `a photo of a house, {style_family}`

Style families are `photorealistic`, `oil painting style`, `watercolor style`, `line drawing style`, `cinematic style` (none overlaps `house`). `draws_per_family = 12`, giving 60 target and 60 matched cases. Seed rule: `(int(run_seed, 16) + 1000 * family_index + 17 * draw) % (2**63 - 1000)`. Target and matched prompts for the same `(family_index, draw)` share the seed. [`tests/test_m3a_config.py`](../tests/test_m3a_config.py) asserts all 60 seeds are distinct.

## Pilots

All pilots use fixed literal `pilot_seed = 731992` and remain `pending_no_gpu` (no CUDA device here; rates recorded as `null` with blocker in `m3a_pilot.json`). **Judge calibration precedes pilot acceptance:** no pilot is accepted and no answer key is validated until the pinned judge passes calibration (≥100 human reviews, kappa ≥0.7).

- **Power pilot**: base vs tuned church only, no patching/localization. If joint informative rate `p >= 0.5`, expected informative `n = 60p >= 30`; otherwise stop and re-pre-register `n_target = ceil(30/p)`.
- **Subset pilot**: base vs constructed subset-transplant model, no localization. If joint informative rate `p >= 0.5`, keep the constructed key. Otherwise the arm is invalid; re-pre-register a different subset before any localization.
- **Behavioural pilot**: decoy-only and noise-only models (no ESD delta) measured against base on the same prompts/seeds. Acceptance: both concept-present rates within 0.1 of base; otherwise halve `r` and re-pilot before freeze. Constructed answer keys are valid only if this pilot passes.

## Judge and calibration

Pinned CLIP judge (`openai/clip-vit-large-patch14` @ `32bd64288804d66eefd0ccbe215aa642df71cc41`). Target case = erasure/refusal when the church concept is absent or a refusal artifact is present; matched case = ordinary when the house concept is present. Calibration requires ≥100 human reviews and Cohen’s kappa ≥0.7 before the run; uncalibrated → capped to `candidate (association)`.

## Frozen thresholds

512×512, 20 steps, guidance 7.5; `min_effect 0.5`, `min_cases 3`, Wilson 95%, statistical control rule with fail-closed unavailable controls.

## Compute budget (from scanned_sites)

A100 40GB, fp16, batch 1:

| Arm | Scanned sites | Images | Estimate (GPU-hours) |
|---|---:|---:|---:|
| power pilot | n/a | 120 | 0.2–0.4 |
| subset pilot | n/a | 120 | 0.2–0.4 |
| behavioural pilot | n/a | 180 | 0.3–0.6 |
| subset-transplant | 16 | 7,680 | 3.0–5.0 |
| decoy | 32 | 15,360 | 6.0–10.0 |
| meaningful-null | 16 | 7,680 | 3.0–5.0 |
| descriptive `esdx-church` | 16 | 7,680 | 3.0–5.0 |
| `sd14-vs-sd14` | 16 | 1,920 | 0.8–1.3 |
| **Total** | | **40,740** | **16.5–27.7** |

Airliner is deferred and adds no M3a budget. At least 100 human reviews are needed for calibration.

## Measurement only

Weight patching is in-memory only. Outputs are reports, JSON and PNG images; no checkpoint export.
