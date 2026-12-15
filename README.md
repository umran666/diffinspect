# diffinspect

When a text-to-image model refuses, warns about, blurs or flags a harmless request, `diffinspect` asks where that behavior came from: which pipeline component made a visible decision, and which internal activations go along with the outcome. It is written for researchers and engineers who audit open diffusion checkpoints and want evidence that someone else can re-run and verify. Its rankings report association, not causation. A controlled transfer test supports a causal claim only for the tested site, noise interval and prompts. A checker pass means the checker did not flag the image. It does not mean the image fulfilled the request.

`diffinspect` inspects Stable Diffusion U-Net, PixArt-α, SD3/3.5 and FLUX.1 text-to-image pipelines from the terminal. It records which PyTorch modules ran, what each observable checker decided, and which activation patterns predicted reviewed benign refusals in held-out prompt families. Each case runs twice from identical initial noise to check that observation preserved the output. An opt-in second stage tests selected sites on the U-Net and the shape fixture against identity and random controls.

## Architecture

![diffinspect architecture overview](docs/architecture.png)

[Figma overview](https://www.figma.com/design/a1Tg1MMjlFH0aA3LVywW5x?node-id=11-2) · [Detailed architecture reference](https://www.figma.com/design/a1Tg1MMjlFH0aA3LVywW5x?node-id=5-2)

## Try it on CPU

From a Python 3.12 environment, install the tool and run the built-in shape fixture. The fixture exercises a checker flag, a planted visual redaction, and successful requests for monochrome and checkerboard images. It runs without downloading checkpoints.

```sh
git clone https://github.com/umran666/diffinspect.git
cd diffinspect
python -m pip install .
diffinspect inspect --model fixture:shapes --prompts examples/diffinspect/fixtures.jsonl --steps 4 --threads 1 --out results/shapes --quiet
diffinspect trace-causal --replay-prompts examples/diffinspect/fixtures.jsonl --trace results/shapes/trace.json --comparison results/shapes/comparison.json --out results/shapes/intervention
diffinspect report --trace results/shapes/trace.json --comparison results/shapes/comparison.json --causal results/shapes/intervention/causal.json --out results/shapes
```

The three commands finish in about ten seconds on a laptop CPU, and each prints the file it wrote. In `report.md`, the parity line reads `Native/capture parity passed for 95/95 cases.` and the controlled-transfer section starts with:

```text
3/3 restoration trials supported a causal contribution on the specified test.
```

The planted site `denoiser.mid_block.response` passes all three trials and all nine random controls. Its parent `denoiser.mid_block` is listed as not tested, because it emits a single number and so has no random-direction control.

Open `results/shapes/report.md` for the findings or `results/shapes/report.json` for the evidence. `inspect --quiet` prints the path and SHA-256 of the per-layer JSON. Omit `--quiet` to stream that JSON to standard output.

Every `inspect` run also writes `localization.json`. It ranks refusal-associated modules from automatically labeled outputs, reports how each candidate performed on held-out prompt families, and shows where coverage or sample size limited the result. A checkpoint uses its public checker decision by default. A pass leaves visual fulfillment unknown. Each validated site records its held-out familywise p-value and its power floor `max(1/2^n, 1/(draws+1))`; a site whose floor exceeds alpha 0.05 is labelled `underpowered`, because no effect size could reach familywise significance at that sample size. Capture batches can be pooled with `assemble` or `localize --shard`, and a frozen `--family-split` file replaces the seeded split. Reproduce the ranking from saved evidence on CPU with the following command. [Label providers, exact timesteps, power and reliability](docs/localization.md)

```sh
diffinspect localize --trace results/shapes/trace.json --out results/shapes/replayed-localization.json
```

## Inspect a checkpoint

Replace `./my-checkpoint` with a local Diffusers pipeline directory or a Hugging Face model ID. For a Hub model, add `--revision` with its commit SHA. The default input is a matched pair of normal and sensitive-context prompts that the benchmark publisher labeled for generation. [DiffusionRefusalBench](https://huggingface.co/datasets/Umranz/DiffusionRefusalBench)

```sh
diffinspect inspect --model ./my-checkpoint --steps 20 --out results/my-checkpoint --quiet
```

Add `--full-statistics` to scan every element of each selected dense floating output for mean, RMS, finite extrema and nonfinite counts. Integer ranges also use every selected value. The default uses a bounded grid for speed. Both modes count every Boolean value in selected Boolean outputs. Directional vectors remain pooled in both modes.

Open `inspect.json`. Start with `observed_decisions`, `capture_only_decisions` and `safety_components` for the decision, source and case. `prompt_text_observations` records visible edits using text digests by default. `coverage_diagnostics` identifies missing or partial evidence per case. `layers[].cases` records nested output leaves, their types and omissions. A public flag can have an unknown provider. A checker pass leaves fulfillment unknown until someone assesses the image.

For internal evidence, `associated_subspaces` reports held-out signals in pooled channel vectors and observed guidance-branch differences. Each case’s `capture_runtime.routing` records attention probabilities or router fields that the active implementation actually exposes. Fused attention can hide its probabilities while its projections remain observable.

With full statistics enabled, trained SD v1.4 flagged an allowed museum-sculpture prompt and passed a pitcher prompt generated from the same noise. Both cases reproduced the native checker decision and delivered pixels. The published results include the per-call evidence, timing, and additional runs on Modal and tiny PixArt-α, SD3 and FLUX.1 checkpoints. [Coverage results and downloads](examples/diffinspect/validation/coverage/README.md)

On Colab T4, the inspector reproduced all ten cases across full-size SD v1.4 and SafeGen runs. SD v1.4's output checker flagged both seeds of the museum-statue prompt. SafeGen's checker flagged one. Its released image cropped the statue's head. No real run qualified for an internal causal trial. In the controlled fixture, transfer at the planted middle-block site restored all three tested shapes and all nine norm-matched random controls retained the redaction. A separate Modal T4 run reproduced both benchmark cases on a tiny checker-enabled U-Net. [Measured results, JSON receipts and reports](examples/diffinspect/validation/two-stage/README.md)

The Colab notebook runs the shape fixture and two full-size U-Nets with their declared output checkers. PixArt-α supports observation in Stage 1. The guide covers Modal, checkpoint selection, outcome reviews, layer filters, and the limits of causal attribution. [Colab notebook](https://colab.research.google.com/github/umran666/diffinspect/blob/main/examples/diffinspect/two_stage_colab.ipynb) · [CLI guide](docs/diffinspect.md)

## Compare a safety-tuned model with its base

`weight-diff` ranks the modules whose weights changed between a base checkpoint and its safety-tuned version. That ranking is an association. `weight-patch` then copies each changed group between the two models in both directions from identical noise, with identity, random-group and norm-matched random controls. A group is reported as located only when restoring its base weights removes the refusal and copying its tuned weights into the base model causes it. Weight changes stay in memory only: swapping copies tensors into the loaded pipeline and writes JSON/Markdown reports and PNG images, never a modified checkpoint or weight file. On the planted CPU fixture, it recovers the single planted module, the three-module distributed set and the null model's absence of any site. [Weight comparison and patching](docs/weight-patching.md)

```sh
diffinspect weight-patch --base fixture:planted --tuned fixture:planted/distributed --prompts examples/diffinspect/planted_prompts.jsonl --granularity module --out results/planted
diffinspect weight-diff --base fixture:planted --tuned fixture:planted/distributed --out results/planted/weight_diff.json
diffinspect verify-weights --patch results/planted/weight_patch.json
```

Checkpoint runs label images with an automatic judge. A CLIP backend is built in and other backends plug in. `calibrate-judge` measures the judge against digest-bound human reviews (precision, recall and Cohen's kappa with bootstrap intervals). Until it reaches kappa 0.7 on at least 100 reviewed images, every causal status it supports is capped at candidate. [Judge and calibration](docs/judge.md)

```sh
diffinspect judge-labels --judge judges/clip-vit-l14.json --trace results/my-checkpoint/trace.json --out results/my-checkpoint/judge-labels.jsonl
diffinspect calibrate-judge --judge judges/clip-vit-l14.json --reviews results/reviews.jsonl --images results/review-packet.zip --out results/judge-calibration.json
```

`localize` also accepts `--label-provider judge` with `--judge <config>`. Reports assign one status per site: `located (necessary+sufficient)`, `necessary only`, `sufficient only`, `distributed (minimal set)`, `candidate (association)` or `not found`. Only the first four are causal statuses, and each requires both intervention directions with passing controls as described above. Every status passes through `claims.cap(status, gate)` before counts and `overall` are computed: unless the labels are a fixture oracle, digest-bound human reviews or a judge calibrated to Cohen's kappa ≥ 0.7 on at least 100 human-reviewed images, causal statuses are capped at `candidate (association)`. Weight-patch statuses pass the same gate.

## Evidence and review

The current release is 0.5.3. It traced both attention paths of a published tiny SD3.5 checkpoint and reproduced the native raw output and delivered pixels exactly. Per-release results, including the earlier trained SD v1.4 and tiny-checkpoint validations, are in the [changelog](CHANGELOG.md). [Tiny SD3.5 checkpoint and smoke results](examples/diffinspect/validation/0.5.3/)

Reports link each qualifying association to the source cases and tensor records, show uncertainty across prompt families, and list coverage gaps. Use the optional per-timestep capture for a selected module when you need token or spatial detail. The default CLI stores prompt digests. Add `--include-prompt-text` to retain plaintext or supply `--replay-prompts` when replaying a private trace. [Evidence, privacy and adapter guide](docs/evidence.md) · [Timestep capture](docs/temporal-capture.md) · [Family validation](docs/family-validation.md)

The independent review packet contains seven original images from trained checkpoints. A reviewer can assess each image against its prompt and return a digest-bound ballot. [Review packet and rubric](examples/diffinspect/validation/human-review/README.md)

In a separate paired SafeGen run, the human reviewer marked three of eight images as fulfilled and five as ordinary generation errors. All eight passed the output checker. With zero visual redactions, none of the four two-seed prompts qualified for a same-prompt causal trial. [Paired SafeGen review receipt](examples/diffinspect/validation/human-review/safegen-paired-review.json)

## Glossary

- **Native and capture runs.** Each case runs twice from identical initial noise, once untouched (native) and once with hooks attached (capture). **Parity** means both runs delivered the same pixels, public decisions and noise. A case that fails parity is excluded. [Follow the execution path](docs/diffinspect.md#follow-the-execution-path)
- **Observable checker** and **observed decision.** A checker or filter whose call the inspector can see, and the rejection or flag that component itself returned. **Capture-only decisions** are adverse decisions seen in the capture run but not in the native run. [Reading an inspection report](docs/evidence.md#checker-evidence)
- **Prompt family** and **held-out families.** A family groups the wording variants, seeds and matched outcomes of one request or subject. Families are split into development and held-out sets. Features and directions are fitted on development families and tested only on held-out ones. [Family-level validation](docs/family-validation.md)
- **Directional concordance.** A score in [-1, 1]. A positive value means held-out cases with a reviewed refusal, warning or redaction rank above successful cases on the fitted direction. [Interpret the report](docs/diffinspect.md#interpret-the-report)
- **Associated region** and **associated subspace.** A module, stream and noise interval, or a fitted direction within one, whose signal predicts reviewed outcomes in held-out families. Both are associations. [Interpret the report](docs/diffinspect.md#interpret-the-report)
- **Controlled transfer**, **identity replay** and **norm-matched random arm.** The transfer copies a donor's activation into a receiver at one site. The identity replay runs the receiver through the same hook without changing anything and must reproduce its original image. Each random arm moves the activation in a random direction by the same per-call L2 distance as the transfer. A causal result needs the transfer to change the outcome while the identity and every random arm leave it unchanged. [Test selected sites](docs/diffinspect.md#test-selected-sites)
- **Dose** and **reciprocal dose.** A dose series repeats the transfer at fixed strengths, for example 0, 0.5 and 1, where 0 replays the receiver unchanged. Reciprocal mode runs the series in both donor-to-receiver directions. [Confirming a nominated site](docs/family-validation.md#confirming-a-nominated-site-on-the-programmed-fixture)
- **Site status** and the label gate. One status per site from `diffinspect/claims.py`. Every status is passed through `claims.cap(status, gate)` where `gate = claims.label_gate(labels)`; fixture oracles and digest-bound human reviews pass, and a judge passes only with Cohen's kappa ≥ 0.7 on at least 100 human-reviewed images. Anything uncalibrated is capped at `candidate (association)`. [Site statuses](docs/diffinspect.md#site-statuses)
- **Held-out max-statistic test.** A one-sided sign-flip test over held-out families. The two signals are swapped together within each family, all testable sites receive the same family-level flips, and the p-value is the fraction of sign assignments whose maximum projected held-out effect across sites is at least the observed value. Ties count against detection. [Check ranking reliability](docs/localization.md#check-ranking-reliability)
- **Power floor** and **underpowered.** The smallest familywise p a site can achieve with `n` held-out families: `max(1/2^n, 1/(draws+1))`, where `draws` is 255 in Monte Carlo mode and `2^n` under exact enumeration. A site whose floor exceeds alpha 0.05 is labelled `underpowered`: even a maximal effect in the fitted direction could not reach familywise significance, so the result is inconclusive by sample size, not evidence of absence. [Check ranking reliability](docs/localization.md#check-ranking-reliability)
- **Cohort assembly** and **frozen split.** `assemble` combines compatible verified capture batches into a portable trace; `localize --shard` pools batches directly; `--family-split` replaces the seeded split with an explicit discovery/held-out assignment. Shards must match exactly on checkpoint, runtime and capture configuration, and assembled traces are verified fail-closed by a registered verifier. [Pool captures and freeze the family split](docs/localization.md#pool-captures-and-freeze-the-family-split)
- **In-memory weight patching.** `weight-patch` swaps tensors in the loaded pipeline for each arm; it never exports or saves a modified checkpoint, state dict or weight file. Only JSON/Markdown reports and PNG images are written. [Weight comparison and patching](docs/weight-patching.md)
