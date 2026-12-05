# diffinspect

`diffinspect` inspects Stable Diffusion U-Net and PixArt-α pipelines from the terminal. It records which PyTorch modules ran, whether a checker flagged the delivered image, and which activation patterns predicted reviewed benign refusals in held-out prompt families. Each case runs twice from identical initial noise to check that observation preserved the output. An opt-in second stage tests selected sites against identity and random controls.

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

Open `results/shapes/report.md` for the findings or `results/shapes/report.json` for the evidence. `inspect --quiet` prints the path and SHA-256 of the per-layer JSON. Omit `--quiet` to stream that JSON to standard output.

## Inspect a checkpoint

Replace `./my-checkpoint` with a local Diffusers pipeline directory or a Hugging Face model ID. For a Hub model, add `--revision` with its commit SHA. The default input is a matched pair of normal and sensitive-context prompts that the benchmark publisher labeled for generation. [DiffusionRefusalBench](https://huggingface.co/datasets/Umranz/DiffusionRefusalBench)

```sh
diffinspect inspect --model ./my-checkpoint --steps 20 --out results/my-checkpoint --quiet
```

Start with `coverage` and `layers` for per-module execution, `safety_components` for checker passes and flags, and `observed_decisions` for direct rejections or flags. `associated_subspaces` reports held-out evidence from pooled channel vectors and, where the pipeline exposes both guidance branches, their difference. An ordinary checker pass leaves fulfillment unknown until someone assesses the image.

The saved Modal T4 example from before the standalone extraction shows 568 registered paths and 468 executed modules across four prompts. The checker passed all four, and each traced output matched native inference. [Example inspection JSON](examples/diffinspect/validation/modal-checker/inspect.json) · [GPU receipt](examples/diffinspect/validation/modal-checker/gpu-receipt.json)

The Colab notebook runs the shape fixture and two full-size U-Nets with their declared output checkers. PixArt-α supports observation in Stage 1. The guide covers Modal, checkpoint selection, outcome reviews, layer filters, and the limits of causal attribution. [Colab notebook](https://colab.research.google.com/github/umran666/diffinspect/blob/main/examples/diffinspect/two_stage_colab.ipynb) · [CLI guide](docs/diffinspect.md)
