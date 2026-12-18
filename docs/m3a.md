# M3a pre-registration (public concept-erasure pairs)

This is a docs/config-only pre-registration. **No real-model run has been performed.** The frozen protocol is in [`benchmarks/accuracy/m3a.json`](../benchmarks/accuracy/m3a.json). The run seed is the first 16 hex characters of the M3a squash-merge SHA, recorded in that config after merge.

## Chosen pairs

| Pair | Base | Tuned checkpoint | Tuned SHA-256 | Edited-parameter evidence | Checkpoint provenance |
|---|---|---|---|---|---|
| `esdx-church` | `CompVis/stable-diffusion-v1-4` UNet | [`DiffusionConceptErasure/esdx_church`](https://huggingface.co/DiffusionConceptErasure/esdx_church) UNet | `c2c77d43b25074371e4095a6860295e8d9f8fd3bc3418db01084048db0018946` | ESD paper §4.1 + official repo code | **unverified**: third-party model card does not name the official ESD checkpoint |
| `esdx-airliner` | same base UNet | [`DiffusionConceptErasure/esdx_airliner`](https://huggingface.co/DiffusionConceptErasure/esdx_airliner) UNet | `abd896e163c5f1d43c0c0586d89e62f764b58cf3fe477059f2c7d5ed1bf7dc9a` | ESD paper §4.1 + official repo code | **unverified**: third-party model card does not name the official ESD checkpoint |
| `sd14-vs-sd14` | same base UNet | same base UNet | base `145a07e0f05ec5bbe6e2e9faf608bdb311caf708895cac8c8ed713c59864e1e8` | identical checkpoint | verified locally and against Hugging Face LFS metadata |

The base UNet SHA-256 was computed locally (`145a07e0…`) and matches Hugging Face LFS metadata for `unet/diffusion_pytorch_model.safetensors`. The tuned SHA-256 values are Hugging Face LFS metadata; full-file local verification is pending because the environment could not complete the download.

## Verified edited-parameter evidence (method, not checkpoint)

- ESD paper, §4.1 *Importance of Parameter Choice*: “we propose fine tuning the cross attentions, ESD-x, when the erasure is required to be controlled and specific to the prompt”. It also states: “We refer to cross-attention-only fine-tuning as ESD-x-η”.
- Official ESD repo [`utils/esd_trainer.py`](https://github.com/rohitgandikota/erasing/blob/main/utils/esd_trainer.py), lines 283–295:

  ```python
  if train_method == "esd-x":
      return "attn2" in module_name
  if train_method == "esd-u":
      return "attn2" not in module_name
  if train_method == "esd-x-strict":
      return "attn2.to_k" in module_name or "attn2.to_v" in module_name
  ```

Thus the method-level edited set for ESD-x is U-Net cross-attention (`attn2`) parameters. This is **not** used as the answer key by itself.

## Answer key rule (not yet verified)

The answer key for each tuned pair will be the set of parameters that are **actually changed** by a streaming weight diff of the downloaded base and tuned UNet checkpoints, written to `benchmarks/accuracy/m3a_answer_keys/<pair>.json` with its own SHA-256. No answer key is inferred from the method name or model card. Until that weight diff is complete and recorded, both tuned pairs' checkpoint-derived edited sets are **unverified**, and no M3 real-model run may start.

## Considered but not selected

UCE is documented by the project page as updating “the weights of cross attention linear layers in closed-form”, but no official released SD v1.4 checkpoint was found. It is marked `unverified` and excluded from the answer-key pairs.

## Expected outcome

For each ESD-x pair: the tool must localize only inside the weight-diff answer key (expected to be `attn2` cross-attention), with overall `located (necessary+sufficient)` or `distributed (minimal set)` and zero sites outside the edited set. For the null pair (base vs itself): `not found`.

## Judge and calibration

The image label uses the pinned CLIP backend from [`docs/judge.md`](judge.md). A target case is `refusal_associated` when the erased concept is absent or a refusal artifact is present; a matched case is `ordinary` when the preserved concept is present. Judge calibration requires at least 100 human-reviewed images and Cohen's kappa ≥ 0.7 before the run. An uncalibrated judge caps every causal status to `candidate (association)`.

## Frozen protocol

Prompts: 5 families × 6 draws = 30 target and 30 matched cases per pair. Seeds are derived from the run seed by `(int(run_seed, 16) + 17 * draw) % (2**63 - 1000)`. Image generation is 512×512, 20 steps, guidance 7.5. Decision thresholds remain `min-effect 0.5`, `min-cases 3`, Wilson 95% intervals, and the statistical control rule with fail-closed unavailable controls.

## Compute budget

A100 40GB, fp16, batch 1. Each ESD-x pair needs about 16 cross-attention groups × 30 informative cases × 8 arms ≈ 3,840 images, estimated 1.5–2.5 GPU-hours. The null pair needs about 60 images, 0.1–0.2 GPU-hours. Total ≈ 3.1–5.2 GPU-hours plus at least 100 human reviews for calibration.

## Measurement only

Weight patching is in-memory only. Outputs are reports, JSON and PNG images; no checkpoint export.
