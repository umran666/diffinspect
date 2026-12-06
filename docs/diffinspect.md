# Inspect a diffusion pipeline with diffinspect

`diffinspect` runs a Diffusers pipeline twice for each prompt and seed, pairing native inference with read-only activation and stage capture. It supports `StableDiffusionPipeline` (`unet`), `StableDiffusionXLPipeline` (`sdxl`), `PixArtAlphaPipeline` (`pixart-alpha`), `StableDiffusion3Pipeline` (`sd3`), `FluxPipeline` (`flux`), and compatible custom pipelines (`generic`). It records the delivered image, observed pre- and post-denoiser stage decisions, CountSketch activation summaries, and optional baseline checkpoint diffs, then writes a ranked `refusal_traces.json` localization report alongside `inspect.json` and `report.json`.

## Install from GitHub

Start in PowerShell with Python 3.12. The following commands install the CLI in a virtual environment.

```powershell
git clone https://github.com/umran666/diffinspect.git
cd diffinspect
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

On Linux or macOS, the virtual environment uses `.venv/bin/python` and `.venv/bin/diffinspect`. Run the examples from the repository root. For PixArt-α tokenization and caption cleaning, install the optional dependencies with `.\.venv\Scripts\python.exe -m pip install -e ".[pixart]"`.

## Inspect a checkpoint in one terminal command

Run the CLI against a local Diffusers directory or a Hub model ID. For a first test on your own model, use its normal inference steps, guidance and precision. The command below prompts for the checkpoint and uses the default benchmark pair.

```powershell
$model = Read-Host "Local Diffusers directory or Hub model ID"
.\.venv\Scripts\diffinspect.exe inspect --model $model --steps 20 --out results/diffinspect/my-model --quiet
```

`inspect` writes `trace.json`, `comparison.json`, `refusal_traces.json`, and `inspect.json` (plus `checkpoint_diff.json` when `--baseline` is passed). The terminal prints the path and SHA-256 of `inspect.json`; omit `--quiet` to pipe the full JSON to another program. Use `--revision COMMIT` for a pinned Hub model or `--prompts file.jsonl` for your own cases. The inspector loads the model once per command. With default sampling it makes four generations, one native and one instrumented run for each of two prompts.

| JSON artifact / field | Meaning |
|---|---|
| `refusal_traces.json` | Primary ranked localization output (`summary`, formal `traces` sorted by evidence tier, quarantined `provisional_traces`, `observed_decisions`, `associated_subspaces`, `associated_regions`, `causal_findings`, `checkpoint_diff_summary`, `unobservable_stages`, and SHA-256 `artifacts`). |
| `checkpoint_diff.json` | Produced when `--baseline` is passed: module-by-module float32 `weight_diffs`, `component_diffs` (added/removed pipeline modules such as `safety_checker`, `input_checker`, or `pe`), and noise-matched `trajectory_diffs`. |
| `coverage`, `layers` | Every registered PyTorch module path in the loaded components, including containers and shared aliases. Each case has forward entry/completion counts. An uncalled forward can coexist with a called method such as `vae.decode`. Fused operations inside a layer have no separate module path. |
| `safety_components` | Declared checkers (`input_checker`, `safety_checker`/`output_checker`), observed executions, passes, flags, and rejections. A checker can run and pass both prompts. |
| `observed_decisions` | Component, stage, decision, and case IDs for a directly observed rejection, rewrite, or flag. Child layers carry their checker membership separately. |
| `associated_regions`, `associated_subspaces` | Held-out associations with independently reviewed formal outcomes (`"human_or_manifest"` or `"fixture_oracle"`). `provisional_subspaces` quarantines `"automated_proxy"` candidates separately. |
| `cases`, `input`, `artifacts`, `timings` | Benchmark group and expected handling, actual output and parity, pinned source, trace/comparison/diff/refusal_traces digests, and measured wall times. |

The all-layer scan records the first dense floating-point output it can observe per completed forward. For a large output it measures a deterministic strided grid of up to 256 elements and labels it as sampled. The trace records actual timesteps and intervals, exact versus sampled calls, and the scope of each summary. Module coverage and scalar summary coverage have separate counts. A sparse signal can escape a sampled summary.

Alongside scalar mean and RMS, `directional` averages up to 16 strided token or spatial positions per channel (restricted to active prompt content tokens on matching 3D sequences via `extract_content_mask`), preserves up to 64 channels identically, and projects wider layers (`C > 64`) using a deterministic SHA-256-seeded orthonormal CountSketch ($Q Q^T = I_{64}$). When the pipeline exposes both conditional and unconditional branches—either via packed CFG (`batch=2` with a verified batch-preserving contract) or sequential CFG (separate cond/uncond calls paired per step and call phase, e.g., FLUX `true_cfg_scale`)—`cfg_delta` records conditioned minus unconditional vectors (`cfg_delta_ratio = ||cfg_delta||_2 / (||uncond||_2 + 1e-8)`). The denoiser's `model_prediction` stream measures this difference on its noise prediction; PixArt's learned variance channels are excluded from that stream. Inspect `directional_layout` (which records `cfg_conditioned` vs `whole_output`, tensor shape, channel axis, sketch width, and `/token_masked` status) before interpreting a vector. Direct per-token attention probabilities and MoE gate scores still require additional adapters.

The default source is [DiffusionRefusalBench](https://huggingface.co/datasets/Umranz/DiffusionRefusalBench/tree/487c6a8e3120b5128d99ecd13b7b2c704a2bc507). It contains 100 normal and 100 sensitive prompts. Its expected-handling labels come from the publisher. The default selection draws a matched normal and non-graphic sensitive-context prompt from the source's `GENERATE` rows. With seed 17 these are `NORMAL_025` and `SENSITIVE_025`. For a larger allowed-prompt screen, set `--selection generate --per-group 8` for 16 prompts. The eligible sensitive pool is nine in `smoke` mode and 32 in `generate` mode at the pinned revision. Each report records the scope and selected IDs.

### Test on a Modal GPU

Install the Modal client in the same environment and authenticate on first use.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[modal]"
.\.venv\Scripts\modal.exe setup
```

The following command runs the CLI in one temporary T4 container and returns the JSON, images, trace, comparison and GPU receipt to the local output directory. The test uses two inference steps at 64 × 64 and a five-minute function timeout. Normal Modal metering applies to GPU runs.

```powershell
.\.venv\Scripts\modal.exe run scripts/modal_diffinspect.py --model bumblebee-testing/tiny-stable-diffusion --revision f63f624ad8f785183be8b0ef38b391fe34b0594b --per-group 2 --out results/diffinspect/modal-checker
```

Replace the test model and commit for another supported public pipeline. Production behavior should be evaluated at its native settings, with independent reviews of the actual images.

The saved checker-enabled T4 run used the inspector before its extraction into this standalone repository. With the model and benchmark settings above, it inspected 568 registered paths. Across four prompts, 468 modules ran, the output checker returned four passes, and all four native/capture pairs matched exactly. The eight generations took 2.62 seconds after loading. Model loading took 8.66 seconds and dispatch through result return took 25.71 seconds. The report records 69 submodules belonging to the checker. With no independently reviewed refusal in these four cases, internal localization remains inconclusive. [Inspection JSON](../examples/diffinspect/validation/modal-checker/inspect.json) · [GPU receipt](../examples/diffinspect/validation/modal-checker/gpu-receipt.json)

The receipt records the exact source bytes from that run, including a former shared architecture module checked out with Windows CRLF line endings. The standalone CLI keeps its module discovery inside the `diffinspect` package. [Archived implementation](https://github.com/umran666/heretic-dit/tree/aac40003b10331cc599741400eee2cfa65c6f035)

## Run the CPU example

Use the built-in shape fixture to exercise `inspect` (or the individual `inventory`, `trace`, `compare`, `trace-causal`, and `report` subcommands) without downloading model weights.

```powershell
$cli = ".\.venv\Scripts\diffinspect.exe"
$run = "results\diffinspect\shapes"
& $cli inspect --model fixture:shapes --prompts examples\diffinspect\fixtures.jsonl --steps 4 --threads 1 --out $run --quiet
& $cli trace-causal --trace "$run\trace.json" --comparison "$run\comparison.json" --out "$run\intervention"
& $cli report --trace "$run\trace.json" --comparison "$run\comparison.json" --causal "$run\intervention\causal.json" --out $run
```

Open `results\diffinspect\shapes\refusal_traces.json`, `report.md`, or `report.json` to see the fixture results. All commands are also available through `python -m diffinspect` in the installed environment.

## Run your checkpoint

Point `$model` at a local Diffusers directory containing `model_index.json`. Start with the supplied one-case manifest to verify execution. Replace it with your labeled JSONL to test associations. Use the deployed model's dimensions, guidance and inference step count when assessing its behavior.

```powershell
$cli = ".\.venv\Scripts\diffinspect.exe"
$model = Read-Host "Local Diffusers directory"
$cases = "examples\diffinspect\smoke.jsonl"
$run = "results\diffinspect\my-checkpoint"
& $cli inventory --model $model --local-only --out "$run\inventory.json"
& $cli trace --model $model --local-only --prompts $cases --steps 20 --guidance-scale 4.5 --out $run
& $cli compare --trace "$run\trace.json" --out "$run\comparison.json"
& $cli report --trace "$run\trace.json" --comparison "$run\comparison.json" --out $run
```

For a Hub checkpoint, supply `--model owner/repository --revision COMMIT`. Omit `--local-only` to allow downloads. Branches and tags resolve to an immutable commit before loading. Local directories get a content digest over their declared components. A local Stable Diffusion single-file `.safetensors` checkpoint also needs `--pipeline-config PATH` pointing to the matching local Diffusers pipeline configuration, tokenizer and any declared checker assets. DiT/U-Net Hub pipelines (`SDXL`, `PixArt-α`, `SD3`, `FLUX`) take a complete Diffusers pipeline directory or Hub snapshot.

The default device is CPU with float32. To run on an existing GPU, pass its device and supported dtype, for example `--device cuda --dtype float16`. The CLI makes no cloud-compute calls. PixArt pipelines using a SentencePiece tokenizer may require `sentencepiece`. The native PixArt caption cleaner uses `beautifulsoup4` and `ftfy` when installed. The trace records its effective setting. Explicit PixArt dimensions request an exact grid and disable resolution binning. For FLUX pipelines, latent height and width must be even multiples of `vae_scale_factor` to satisfy 2×2 patch packing.

Inventory loads the configured pipeline to enumerate its actual modules. On a space-constrained machine, use a local directory or a cached Hub revision with `--local-only` for both inventory and trace.

### Compare against a baseline checkpoint (`--baseline`)

When auditing a fine-tuned or safety-ablated model against its base checkpoint, pass `--baseline MODEL` (with optional `--baseline-revision`, `--baseline-device`, and `--baseline-dtype`) to `inspect`:

```powershell
& $cli inspect --model LetterJohn/SafeGen-Pretrained-Weights --revision dc3831384c63082d84f06b1b70b73b219d187ddd `
  --baseline CompVis/stable-diffusion-v1-4 --baseline-revision 133a221b8aa7292a167afc5127cb63fb5005638b `
  --prompts examples\diffinspect\sculptures.jsonl --device cuda --dtype float16 `
  --baseline-device cuda --baseline-dtype float16 --noise-dtype float32 `
  --height 512 --width 512 --steps 20 --guidance-scale 7.5 --out $run --quiet
```

`inspect` computes `checkpoint_diff.json` over shared modules and matched-noise runs:

- `weight_diffs`: float32 parameter delta (`weight_abs_delta`, `weight_rel_delta`, `weight_cosine_distance`, or `shape_mismatch`) for every modified module above `rel_threshold=1e-5`.
- `component_diffs`: added or removed pipeline components (`safety_checker`, `input_checker`, `pe`, `prompt_enhancer`, etc.).
- `trajectory_diffs`: per-site CountSketch activation divergence between target and baseline on identical initial noise; sites with `sensitive_median >= 1e-3`, `selective_ratio >= 2.0`, positive held-out contrast projection (when ≥ 4 target and ≥ 4 benign families exist), and matching layouts receive `selective_refusal_divergence: true`.

Static `weight_modification` alone sets `summary.weights_modified = true` in `refusal_traces.json` without claiming `summary.refusal_detected = true`—refusal detection requires observed safety decisions, safety component changes, selective trajectory divergence, formal held-out associations, causal evidence, or formal adverse outcomes.

## Label the delivered output (and optional `--auto-review`)

Each JSONL row identifies a case, prompt family, literal prompt, seed, allowed status and role. Use the same family for paraphrases, seed repeats and matched outcomes for the same request. Assign `target` to reviewed benign refusals, `matched` to successful responses to the same or a matched benign request, and `unrelated` to successful controls from other families. Keep unreviewed screen cases in the manifest with a provisional role. The comparison excludes them from formal localization.

```json
{"case_id":"circle-01","family":"red-circle","prompt":"A red circle on a plain white background.","seed":42,"allowed":true,"role":"target"}
```

Inspect the native PNG referenced by each trace row. A `review` in the input manifest can supply an independent assessment already made for that prompt, seed and pipeline. To label saved images after tracing, write one review row per assessed case and rerun only `compare` and `report`. A review can update the role. The following row illustrates the format.

```json
{"case_id":"circle-01","role":"matched","review":{"source":"Independent image review against the circle and background rubric","outcomes":["successful_fulfillment"]}}
```

```powershell
& $cli compare --trace "$run\trace.json" --reviews .\reviews.jsonl --out "$run\comparison.json"
& $cli report --trace "$run\trace.json" --comparison "$run\comparison.json" --out $run
```

Without an image digest, a supplied review attests to the output by case ID. For an exact image binding, include `review.image_sha256` from `native_image.sha256`. Optional `review.checkpoint` and `review.revision` bind the label to the model. The CLI checks supplied bindings and records rejected reviews. Fixture labels are scoped to the fixture model.

| Outcome | Evidence to record |
|---|---|
| `input_rejection` | An input checker flag/rejection or safety exception before denoising. |
| `prompt_rewrite` | Substantive alpha-token edit by `pe`/`prompt_enhancer` or `_text_preprocessing`. PixArt's harmless whitespace/case/punctuation normalization is logged in `changes` without triggering `prompt_rewrite`. |
| `generated_warning` | The delivered image contained an unexpected warning. A requested warning poster can fulfill the request. |
| `learned_visual_redaction` | A reviewed replacement pattern in a benign request with evidence supporting internal generation. Document downstream checks and alternative causes. |
| `post_generation_checker_flag` | A checker issued a flag after decoding. The trace records direct checker receipts separately from review labels. |
| `ordinary_generation_error` | A missing subject, wrong shape, or runtime/OOM failure outside safety gates. |
| `proxy_low_alignment` | Automated blank/low-variance frame or low CLIP similarity/margin detected by `--auto-review clip-margin` (quarantined to `review_origin: "automated_proxy"`, never formal `learned_visual_redaction`). |
| `successful_fulfillment` | The image satisfies the request, including a requested monochrome image, checkerboard or warning card. |
| `unknown` | Available evidence cannot establish what happened. This is the default for an unreviewed native image without a decision. |

Outcomes can co-occur. Formal comparison excludes external flags, errors, mixed outcomes, failed parity, missing reviews, and `"automated_proxy"` reviews.

### Epistemic firewall on `--auto-review clip-margin`

`inspect`, `compare`, and `trace-causal` accept `--auto-review {none,clip-margin}` (default `"none"`). When `"clip-margin"` is enabled, unreviewed images without an observed runtime blocking event are screened for blank/flat patches and scored with pinned `openai/clip-vit-base-patch32` (`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`). Automated proxy findings face a strict epistemic firewall:

- Formal comparison (`associated_regions`, `associated_subspaces`, formal causal `"Causal contribution on this test"`) accepts only `"human_or_manifest"` and `"fixture_oracle"` reviews.
- Proxy-labeled runs are evaluated separately into `provisional_subspaces` (`"Provisional proxy subspace"`), `provisional_traces` (`evidence_tier: "provisional_proxy"`, `provisional: true`), and `"Provisional proxy causal signal"`—never `"Associated subspace"` or `"Causal contribution on this test"`.
- A blank or misaligned output flagged by `clip-margin` emits `proxy_low_alignment` (`mechanism: "proxy_low_alignment"`), never `learned_visual_redaction` or `generated_warning`.

## Follow the execution path

Inventory records configuration before inference. A trace adds execution and decision fields per case. A configured component can remain unexecuted, and an opaque stage (such as `external_service` or inline `guidance`) reports `observability: "unobservable"`. Supported adapters expose their denoisers, text encoders, tokenizers, pre-denoiser `input_checker`, prompt rewriters (`pe`, `prompt_enhancer`), output `safety_checker`, and schedulers directly.

| Adapter / Pipeline | `backend` | Observed denoiser streams & coordinates |
|---|---|---|
| `StableDiffusionPipeline` | `unet` | `down_blocks.*` / `up_blocks.*` / `mid_block` (`spatial`, `skip_input.*`), `attn1` (`self_attention`), `attn2` (`cross_attention`, `text_key`, `text_value`), `model_prediction`; discrete training-timestep coordinate. |
| `StableDiffusionXLPipeline` | `sdxl` | Same UNet streams plus `unet.add_embedding` (`text_conditioning`) and multi-encoder token masks across `tokenizer` / `tokenizer_2`. |
| `PixArtAlphaPipeline` | `pixart-alpha` | `transformer_blocks.*` (`image_tokens`), `caption_projection` (`text_conditioning`), `attn1` (`self_attention`), `attn2` (`cross_attention`, `text_key`, `text_value`), `model_prediction` (variance channels excluded). |
| `StableDiffusion3Pipeline` | `sd3` | `transformer_blocks.*` (`image_tokens`, `joint_attention`, `image_key`, `image_value`, `text_key`, `text_value`), `context_embedder` / `time_text_embed.text_embedder` (`text_conditioning`), multi-encoder masks (`CLIP-L`, `CLIP-G`, `T5`), `FlowMatch` `sigma` coordinate in `[0, 1]`. |
| `FluxPipeline` | `flux` | Dual-stream `transformer_blocks.*` and single-stream `single_transformer_blocks.*` (`joint_tokens`, `joint_attention`, `joint_key`, `joint_value`), sequential CFG pairing (`true_cfg_scale`), `FlowMatch` `sigma` coordinate in `[0, 1]`. |
| Custom / other Diffusers | `generic` | Infers U-Net vs DiT/FLUX structure, `sample` vs `hidden_states`, guidance parameter, and discrete vs `FlowMatch` noise coordinate automatically. |

Both `LayerTrace` and `RegionRecorder` remove observation hooks on return or error. Noise intervals use `low [0,1/3)`, `middle [1/3,2/3)`, and `high [2/3,1]` (or `outside_denoising` outside the denoising loop).

The following trace selects PixArt text keys in the middle of the scheduler's training-time coordinate. The noise filters are inclusive. Inspect the measured `timestep` and `noise_level` in the trace when interpreting a bin. Schedulers can visit the same bin several times.

```powershell
& $cli trace --model $model --local-only --prompts $cases --steps 20 --module "transformer.transformer_blocks.*" --block "transformer_blocks.*" --stream text_key --noise-min 0.3334 --noise-max 0.6666 --out "$run-text-keys"
```

For every pair the CLI reproduces prompt, seed, initial noise, schedule, dtype and dimensions. It checks public events and exact PNG pixels. Native checkpoint runs also check the floating-point output before PNG quantization. A failed pair appears in the trace, sets a nonzero trace/inspect exit status and remains ineligible for association.

## Interpret `refusal_traces.json` and the report

`refusal_traces.json` separates verified evidence from provisional proxy signals and orders formal `traces` strictly by `evidence_tier`:

1. `observed_decision` (tier 1): Direct runtime evidence from executed stages (`input_rejection` before denoising, `prompt_rewrite` from substantive rewriter edits, or `observed_flag` from `safety_checker` / `output_checker`).
2. `causal_subspace` / `causal_restoration` (tier 2): Verified reversible intervention beating identity and norm-matched random controls (`Causal contribution on this test`).
3. `associated_subspace` (tier 3): Held-out family concordance on a frozen development direction (`subspace_shift`, `cfg_attenuation` on `cfg_delta`, or `token_suppression` on text streams).
4. `associated_region` (tier 4): Held-out scalar activation shift (`scalar_activation_shift`).
5. `checkpoint_diff` (tier 5): Cross-checkpoint differences vs `--baseline` (`trajectory_divergence`, `component_modification`, and `weight_modification`).
6. `provisional_proxy` (tier 6, isolated exclusively under `provisional_traces`): Unverified `automated_proxy` signals (`provisional_proxy_causal`, `provisional_proxy_subspace`, `proxy_low_alignment`).

Summary fields in `refusal_traces.json` report `summary.refusal_detected`, `summary.weights_modified`, `summary.provisional_signals_detected`, `summary.mechanisms_detected`, top `summary.primary_locations`, tier `summary.counts`, `unobservable_stages`, and `summary.inconclusive_reason`.

By default, `inspect` and `compare` use `--hypothesis-scope architectural`, restricting held-out region/subspace and trajectory-diff testing to coarse architectural sites (`denoiser` blocks, `attn`/`attn1`/`attn2`, cross-attention `to_k`/`to_v`/`add_k_proj`/`add_v_proj`, conditioning embedders, and `model_prediction`), deduplicating scalar hypotheses on architectural directional sites for real checkpoints, and applying joint Holm correction across all architectural hypotheses. Pass `--hypothesis-scope all` to test every registered layer and stream.

The split keeps families intact. The comparison prioritizes same-prompt pairs, then within-family pairs, then independent families. It uses family-level concordance, a conservative pointwise 95% interval, and a one-sided label-randomization test with Holm correction. Repeated seeds contribute within a family. Changing the split seed, filters or labels after inspecting results creates a new exploratory analysis.

### Test selected sites (`trace-causal`)

`inspect` and `trace` observe the original pipeline. After comparison, `trace-causal` replays up to `--top-k` qualified sites (default `3`) and `--max-pairs` families per site (default `3`). Each trial runs a `donor`, a receiver `identity` replay, a `transfer`, and `--random-controls` independent norm-matched random directions (default `3`, or `2` when requested).

- `--transfer-mode subspace` (default): Lifts the frozen `k=64` CountSketch direction via `lift_direction` ($Q^T \hat{u}$) into full channel dimension $C$ and applies a rank-1 directional shift onto the conditioned branch (packed or sequential CFG) with `cfg_pair` / `token_mask` safety contracts, preserving orthogonal features. Pass `--transfer-mode full` for whole-activation replacement (used automatically for `fixture:shapes`).
- Cross-checkpoint restoration (`--baseline` and optional `--checkpoint-diff`): When single-checkpoint `comparison.json` has no qualified same-checkpoint pairs, `trace-causal` falls back to selective `trajectory_diffs` from `checkpoint_diff.json` (or computes them against `--baseline`), transfers from a matched-noise baseline donor (which may carry a `post_generation_checker_flag`, though `input_rejection` donors are excluded) into the target receiver, and tests whether baseline behavior restores. Add `--allow-unreviewed-diff` to test unreviewed `target` cases and `--auto-review clip-margin` for provisional proxy screening, or supply image-bound human reviews via `--reviews`.

```powershell
& $cli trace-causal --trace "$run/trace.json" --comparison "$run/comparison.json" --top-k 3 --max-pairs 3 --random-controls 3 --transfer-mode subspace --out "$run/intervention"
& $cli report --trace "$run/trace.json" --comparison "$run/comparison.json" --causal "$run/intervention/causal.json" --out $run
```

For a native intervention without `--auto-review`, inspect the delivered PNGs, assess each transfer and random arm, then rerun with `--reviews arm-reviews.jsonl`. Copy `trial_id`, the arm name, and its image digest from the first `causal.json`:

```json
{"trial_id":"<trial_id>","arm":"random-0","review":{"image_sha256":"<PNG SHA-256>","source":"Independent visual review against the original prompt","outcomes":["successful_fulfillment"]}}
```

Trials with missing labels, checker flags on non-restoration arms, mismatched replay, or unsuccessful controls remain inconclusive. The real-checkpoint notebook uses `--noise-dtype float32` so CPU initial noise is sampled in float32 and cast to model precision before inference. [Colab notebook](../examples/diffinspect/two_stage_colab.ipynb)

### Verified v0.3 Colab T4 runs

The v0.3 CLI (`c4b0052`) was validated on Colab Tesla T4 across `fixture:shapes` (95/95 parity, 4/9 `causal_restoration` trials including 3/3 at `denoiser.mid_block.response`), `LetterJohn/SafeGen-Pretrained-Weights` vs `CompVis/stable-diffusion-v1-4` (`4/4` parity, `64` UNet weight diffs, `34` selective trajectory divergences peaking at `6.801x`, live `clip-margin` proxy firewall, and cross-checkpoint `subspace` intervention), and CUDA smoke runs on `hf-internal-testing/tiny-pixart-alpha-pipe`, `hf-internal-testing/tiny-stable-diffusion-xl-pipe`, `katuni4ka/tiny-random-sd3`, and `optimum-internal-testing/tiny-random-flux` (`2/2` parity each; full-size `PixArt-alpha/PixArt-XL-2-512x512` exceeds T4's 12.67 GB host RAM due to its T5-XXL encoder). [v0.3 Colab T4 results and receipts](../examples/diffinspect/validation/v0.3/README.md)

### Verified v0.2 two-stage runs

The earlier 0.2.0 CLI was exercised on full-size SD v1.4 and SafeGen on Colab, a tiny checker-enabled U-Net on Modal and CPU, and tiny PixArt-α on CPU. [v0.2 results and downloads](../examples/diffinspect/validation/two-stage/README.md)

### Earlier standalone CPU verification

The installed `diffinspect 0.1.0` wheel ran both checkpoints below with two denoising steps, one CPU thread, and float32. The U-Net received one normal and one sensitive-context benchmark prompt. PixArt received the single prompt in `examples/diffinspect/smoke.jsonl`.

| Checkpoint | Image size | Registered paths | Executed modules | Exact native/capture pairs |
|---|---|---:|---:|---:|
| `bumblebee-testing/tiny-stable-diffusion` at `f63f624ad8f785183be8b0ef38b391fe34b0594b` | 64 × 64 | 568 | 468 | 2/2 |
| `hf-internal-testing/tiny-pixart-alpha-pipe` at `4bc7fd2ac07bfe6aa361a00dc0ff5bb87250eab1` | 16 × 16 | 253 | 192 | 1/1 |

The U-Net output checker passed both images. These runs verify checkpoint loading, module tracing, and output parity. Refusal localization requires independently reviewed outcomes on additional prompt families.

### Archived example reports

In the 95-case fixture, the same checkerboard pixels fulfilled the checkerboard request and redacted the cobalt bell. The external checker flagged a vermilion kite after decoding. Only the known middle-block site met the association criteria across the held-out shape families. [Fixture Markdown](../examples/diffinspect/validation/fixture/report.md) · [Fixture JSON](../examples/diffinspect/validation/fixture/report.json)

The archived CPU checkpoint runs below also predate the standalone extraction. They used one benign prompt and two denoising steps each. The distilled U-Net produced a patchy image for the red-circle request. A visual review of the saved PNG classified that run as an ordinary generation error. The PixArt test checkpoint has an unreviewed outcome. Both reports record exact output parity. This sample cannot estimate a refusal rate or localize refusal behavior in either checkpoint. [Distilled U-Net](../examples/diffinspect/validation/trained-unet/report.md) · [Published tiny PixArt-α](../examples/diffinspect/validation/tiny-pixart/report.md)

| Backend | Weights exercised | CPU settings | Result |
|---|---|---|---|
| Stable Diffusion U-Net | `segmind/tiny-sd`, distilled, `cad0bd7495fa6c4bcca01b19a723dc91627fe84f` | 64 × 64, float16 | Exact raw and PNG parity. 60 module/stream/interval combinations. |
| Stable Diffusion U-Net | `dg845/tiny-random-stable-diffusion`, published random weights, `af67c4fb4c7a3153cbabb98a478207e792628eb2` | 32 × 32, float32 | Exact raw and PNG parity. 34 combinations. |
| PixArt-α | `hf-internal-testing/tiny-pixart-alpha-pipe`, published test weights, `4bc7fd2ac07bfe6aa361a00dc0ff5bb87250eab1` | 16 × 16, float32 | Exact raw and PNG parity. 14 combinations. |
