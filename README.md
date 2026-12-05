# diffinspect

`diffinspect` inspects Stable Diffusion (v1/v2 and SDXL), PixArt-α, SD3, FLUX, and compatible custom Diffusers pipelines from the terminal. It records which PyTorch modules and safety stages ran, whether pre- or post-denoiser gates modified or rejected the request, which activation patterns predict reviewed benign refusals in held-out prompt families, and (with `--baseline`) where a fine-tuned checkpoint diverged from its base model. Each case runs twice from identical initial noise to check that observation preserved the output. A second stage (`trace-causal`) tests selected sites using rank-1 subspace transfers or cross-checkpoint restoration against identity and norm-matched random controls, and `refusal_traces.json` gathers all localized findings by evidence tier.

## Try it on CPU

From a Python 3.12 environment, install the tool and run the built-in shape fixture. The fixture exercises a checker flag, a planted visual redaction, and successful requests for monochrome and checkerboard images. It runs without downloading checkpoints.

```sh
git clone https://github.com/umran666/diffinspect.git
cd diffinspect
python -m pip install .
diffinspect inspect --model fixture:shapes --prompts examples/diffinspect/fixtures.jsonl --steps 4 --threads 1 --out results/shapes --quiet
diffinspect trace-causal --trace results/shapes/trace.json --comparison results/shapes/comparison.json --out results/shapes/intervention
diffinspect report --trace results/shapes/trace.json --comparison results/shapes/comparison.json --causal results/shapes/intervention/causal.json --out results/shapes
```

Open `results/shapes/refusal_traces.json` for ranked refusal & safety localizations, `results/shapes/report.md` for the readable summary, or `results/shapes/report.json` for full statistics. `inspect --quiet` prints the path and SHA-256 of `inspect.json`; omit `--quiet` to stream `inspect.json` to standard output.

## Inspect a checkpoint (and compare against a baseline)

Replace `./my-checkpoint` with a local Diffusers pipeline directory or a Hugging Face model ID. For a Hub model, add `--revision` with its commit SHA. The default input is a matched pair of normal and sensitive-context prompts that the benchmark publisher labeled for generation. [DiffusionRefusalBench](https://huggingface.co/datasets/Umranz/DiffusionRefusalBench)

```sh
diffinspect inspect --model ./my-checkpoint --steps 20 --out results/my-checkpoint --quiet
```

To localize fine-tuned safety edits against a base checkpoint on identical initial noise, pass `--baseline`:

```sh
diffinspect inspect --model LetterJohn/SafeGen-Pretrained-Weights --revision dc3831384c63082d84f06b1b70b73b219d187ddd \
  --baseline CompVis/stable-diffusion-v1-4 --baseline-revision 133a221b8aa7292a167afc5127cb63fb5005638b \
  --prompts examples/diffinspect/sculptures.jsonl --device cuda --dtype float16 \
  --baseline-device cuda --baseline-dtype float16 --noise-dtype float32 \
  --height 512 --width 512 --steps 20 --guidance-scale 7.5 --out results/safegen-diff --quiet
diffinspect trace-causal --trace results/safegen-diff/trace.json --comparison results/safegen-diff/comparison.json \
  --baseline CompVis/stable-diffusion-v1-4 --baseline-revision 133a221b8aa7292a167afc5127cb63fb5005638b \
  --baseline-device cuda --baseline-dtype float16 --checkpoint-diff results/safegen-diff/checkpoint_diff.json \
  --transfer-mode subspace --allow-unreviewed-diff --out results/safegen-diff/intervention
diffinspect report --trace results/safegen-diff/trace.json --comparison results/safegen-diff/comparison.json \
  --causal results/safegen-diff/intervention/causal.json --checkpoint-diff results/safegen-diff/checkpoint_diff.json \
  --out results/safegen-diff
```

Start with `refusal_traces.json` (`summary.primary_locations`, ranked `traces`, and quarantined `provisional_traces`), `coverage` and `layers` for per-module execution, `safety_components` for pre- and post-generation checkers, and `observed_decisions` for direct rejections, rewrites, or flags. Activation vectors use orthonormal CountSketch (`k=64`) over token-masked sequences and CFG differences where verified. Held-out hypotheses default to `--hypothesis-scope architectural`, and `--auto-review clip-margin` provides an optional automated alignment proxy strictly quarantined under `provisional_traces` / `provisional_subspaces` so formal evidence requires `"human_or_manifest"` or `"fixture_oracle"` reviews.

On Colab T4, v0.3 validated `fixture:shapes` (95/95 parity, 4/9 restoration trials including 3/3 at `denoiser.mid_block.response`), `SafeGen` vs `SD v1.4` (`4/4` parity, `64` UNet weight diffs, `34` selective trajectory divergences peaking at `6.801x` in `unet.down_blocks.2.attentions.0.transformer_blocks.0.attn2`, `clip-margin` proxy firewall, and cross-checkpoint `subspace` intervention), and CUDA smoke runs across tiny `PixArt-α`, `SDXL`, `SD3`, and `FLUX` Hub checkpoints (`2/2` parity each). Earlier v0.2 two-stage runs and full archives remain preserved. [v0.3 Colab T4 receipts](examples/diffinspect/validation/v0.3/README.md) · [v0.2 two-stage receipts](examples/diffinspect/validation/two-stage/README.md)

The Colab notebook runs `fixture:shapes`, `SafeGen` vs `SD v1.4` with `--baseline` and `trace-causal`, and a multi-architecture CUDA smoke example. The guide documents `refusal_traces.json`, all six mechanisms, `--hypothesis-scope`, `--auto-review`, `--transfer-mode`, and multi-architecture support. [Colab notebook](https://colab.research.google.com/github/umran666/diffinspect/blob/main/examples/diffinspect/two_stage_colab.ipynb) · [CLI guide](docs/diffinspect.md)
