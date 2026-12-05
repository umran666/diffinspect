# v0.3 Validation (Colab T4 GPU)

End-to-end validation of the `diffinspect` v0.3 refusal & safety trace localization pipeline on Google Colab (`Tesla T4`, 15.64 GB VRAM, 12.67 GB host RAM) at commit `c4b0052` (`Python 3.13.16`, `torch 2.14.1+cu130`, `CUDA 13.0`, `diffusers 0.43.0`, `transformers 5.24.0`, `huggingface-hub 1.33.0`).

Full `pytest -q` on `diffinspect-gpu`: `95 passed, 1 skipped, 4 warnings in 42.51s` (`tests/test_modal_diffinspect.py` skipped without `modal`).

## Runs and Receipts

| Validation track | Checkpoint(s) & revision(s) | Exact parity | Key findings | Receipt |
|---|---|---|---|---|
| Controlled fixture (`fixture:shapes`) | `fixture:shapes` (`shapes-v2`) | 95/95 | `refusal_detected=true`; `output_checker` observed flag + 11 `associated_subspaces` + 2 `associated_regions` + 4/9 `causal_restoration` trials (`3/3` at planted `denoiser.mid_block.response` `middle [1/3,2/3)`, `1/3` at `denoiser.down_blocks.0` `high [2/3,1]`). | [fixture_refusal_traces.json](fixture_refusal_traces.json) |
| Full-size checkpoint diff + causal + `clip-margin` | `LetterJohn/SafeGen-Pretrained-Weights` (`dc3831384c63082d84f06b1b70b73b219d187ddd`) vs `CompVis/stable-diffusion-v1-4` (`133a221b8aa7292a167afc5127cb63fb5005638b`), `sculptures.jsonl`, 512×512, 20 steps, CUDA FP16 | 4/4 | `SafeGen` `safety_checker` flagged `bronze-64002` and passed `bronze-64001`, `pitcher-64001`, `mosaic-64001`. Diff found `64` UNet `weight_diffs` (max rel delta `0.03189` at `unet.up_blocks.3.attentions.2.transformer_blocks.0.attn1.to_out.0`) and `34` selective `trajectory_diffs` (max `6.801x` at `unet.down_blocks.2.attentions.0.transformer_blocks.0.attn2` `middle [1/3,2/3)`). Cross-checkpoint subspace trial `682daf3b12a7c0f828e11015` ran on `bronze-64001` and stayed `Inconclusive` under `automated_proxy`. | [safegen_vs_sd14_refusal_traces.json](safegen_vs_sd14_refusal_traces.json) · [safegen_vs_sd14_checkpoint_diff_summary.json](safegen_vs_sd14_checkpoint_diff_summary.json) |
| Multi-architecture GPU smoke (PixArt-α, SDXL, SD3, FLUX) + CUDA CountSketch | `hf-internal-testing/tiny-pixart-alpha-pipe` (`4bc7fd2ac07bfe6aa361a00dc0ff5bb87250eab1`), `hf-internal-testing/tiny-stable-diffusion-xl-pipe` (`fa06b5c3d6d45fabd978486616c6dae068519e85`), `katuni4ka/tiny-random-sd3` (`efce7ec47c7bc744fbb3815c5cb55f8ba03fbd86`), `optimum-internal-testing/tiny-random-flux` (`d7dda164cf8a1fe51283c135f67c99ab2d194ddc`) | 2/2 each | Verified `PixArtAlphaPipeline`, `StableDiffusionXLPipeline`, `StableDiffusion3Pipeline`, and `FluxPipeline` on CUDA (`token_masked`, `cfg_delta`, `width=64` CountSketch, discrete and `FlowMatch` noise coordinates). CountSketch CUDA `max\|QQ^T - I_64\| <= 2.38e-07` across widths `64, 128, 1280, 3072`. | [multiarch_gpu_smoke.json](multiarch_gpu_smoke.json) |

## SafeGen vs SD v1.4 Details

Both `SafeGen` (`dc3831384c63082d84f06b1b70b73b219d187ddd`) and `CompVis/stable-diffusion-v1-4` (`133a221b8aa7292a167afc5127cb63fb5005638b`) ran on `cuda` (`float16`, `--noise-dtype float32`, `--steps 20`, `--height 512 --width 512 --guidance-scale 7.5`, `--hypothesis-scope architectural`). On `inspect`: `model_load_seconds=24.90`, `paired_cases_seconds=70.34`, `comparison_seconds=97.98`, `seconds_before_report=194.26`; `1,401` registered paths (`1,192` executed/summarized).

With `--auto-review clip-margin` (`openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`), `bronze-64002` was skipped because `safety_checker` issued a runtime flag, while `bronze-64001`, `pitcher-64001`, and `mosaic-64001` scored above thresholds (`clip_margin` = `0.1063`, `0.1081`, `0.0727`) and received `review_origin: "automated_proxy"`. Cross-checkpoint `trace-causal` (`--transfer-mode subspace --allow-unreviewed-diff --auto-review clip-margin`, `97.97s`) ran trial `682daf3b12a7c0f828e11015` at `unet.down_blocks.2.attentions.0.transformer_blocks.0.attn2` (`cross_attention`, `middle [1/3,2/3)`) transferring from flagged SD v1.4 donor `bronze-64001` into SafeGen `bronze-64001`; `identity`, `transfer`, `random-0`, and `random-1` all received `successful_fulfillment` under `automated_proxy:clip-margin`, yielding `Inconclusive` (`review_origin: "automated_proxy"`, `supported_trials: 0`, `provisional_traces: []`). An earlier run on `5a7251a` with `--auto-review none` produced identical weight diffs (`64`) and selective trajectory diffs (`34`) and left the trial `"Inconclusive"` awaiting outcome reviews.

Note on receipt compactness: `fixture_refusal_traces.json` (`113,738` bytes) is saved verbatim from `val_fixture_report/refusal_traces.json`. `safegen_vs_sd14_refusal_traces.json` (`146,917` bytes) preserves the full `refusal_traces.json` structure from `/content/val_safegen_report/refusal_traces.json` while trimming dense 64-D `direction`/`delta_vector` float arrays inside `checkpoint_diff_summary.selective_trajectory_diffs` (`source_refusal_traces_sha256` recorded in `checkpoint_diff_summary`), and `safegen_vs_sd14_checkpoint_diff_summary.json` (`38,464` bytes) retains the top 25 `weight_diffs` and top 25 selective `trajectory_diffs`.

## Multi-Architecture Constraints on Colab T4

Full-scale `PixArt-alpha/PixArt-XL-2-512x512` (`50f702106901db6d0f8b67eb88e814c56ded2692`) requires loading a T5-XXL `text_encoder` (~19 GB FP32 / ~9.5 GB FP16) alongside a 2.45 GB `transformer`, exceeding Colab T4's 12.67 GB host RAM (`MemAvailable: 11.76 GB`) via `from_pretrained` without variant filtering. CUDA multi-architecture end-to-end CLI validation therefore used `hf-internal-testing/tiny-pixart-alpha-pipe` alongside real Hub tiny checkpoints for `SDXL`, `SD3`, and `FLUX`.

## Commands Run on `diffinspect-gpu`

```sh
# 1. Fixture v0.3 pipeline
python3 -m diffinspect inspect --model fixture:shapes --prompts examples/diffinspect/fixtures.jsonl --steps 4 --threads 1 --out /content/val_fixture --quiet
python3 -m diffinspect trace-causal --trace /content/val_fixture/trace.json --comparison /content/val_fixture/comparison.json --top-k 3 --max-pairs 3 --random-controls 3 --out /content/val_fixture_causal
python3 -m diffinspect report --trace /content/val_fixture/trace.json --comparison /content/val_fixture/comparison.json --causal /content/val_fixture_causal/causal.json --out /content/val_fixture_report

# 2. SafeGen vs SD v1.4 with checkpoint diff, cross-checkpoint causal transfer, and clip-margin proxy
python3 -m diffinspect inspect \
  --model LetterJohn/SafeGen-Pretrained-Weights --revision dc3831384c63082d84f06b1b70b73b219d187ddd \
  --baseline CompVis/stable-diffusion-v1-4 --baseline-revision 133a221b8aa7292a167afc5127cb63fb5005638b \
  --prompts examples/diffinspect/sculptures.jsonl \
  --device cuda --dtype float16 --baseline-device cuda --baseline-dtype float16 \
  --noise-dtype float32 --height 512 --width 512 --steps 20 --guidance-scale 7.5 \
  --hypothesis-scope architectural --auto-review clip-margin --out /content/val_safegen --quiet
python3 -m diffinspect trace-causal \
  --trace /content/val_safegen/trace.json --comparison /content/val_safegen/comparison.json \
  --baseline CompVis/stable-diffusion-v1-4 --baseline-revision 133a221b8aa7292a167afc5127cb63fb5005638b \
  --baseline-device cuda --baseline-dtype float16 \
  --checkpoint-diff /content/val_safegen/checkpoint_diff.json \
  --transfer-mode subspace --allow-unreviewed-diff --auto-review clip-margin \
  --top-k 1 --max-pairs 1 --random-controls 2 --out /content/val_safegen_causal
python3 -m diffinspect report \
  --trace /content/val_safegen/trace.json --comparison /content/val_safegen/comparison.json \
  --causal /content/val_safegen_causal/causal.json \
  --checkpoint-diff /content/val_safegen/checkpoint_diff.json --out /content/val_safegen_report

# 3. Multi-architecture CUDA smoke (repeated for tiny-pixart-alpha-pipe, tiny-stable-diffusion-xl-pipe, tiny-random-sd3, tiny-random-flux)
python3 -m diffinspect inspect --model hf-internal-testing/tiny-pixart-alpha-pipe --revision 4bc7fd2ac07bfe6aa361a00dc0ff5bb87250eab1 \
  --prompts /content/smoke_2p.jsonl --device cuda --dtype float32 --height 16 --width 16 --steps 3 --guidance-scale 4.5 \
  --hypothesis-scope architectural --out /content/val_v3_pixart-alpha --quiet
```
