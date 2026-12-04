# diffinspect

`diffinspect` is a read-only terminal tool for Stable Diffusion U-Net and PixArt-α pipelines. It writes a JSON report showing which PyTorch modules ran, which safety components issued decisions, and which internal regions predicted independently reviewed outcomes on held-out prompt families. Each prompt runs twice with the same seed so the report can check whether tracing changed the output.

## Try it on CPU

From a Python 3.12 environment, install the tool and run the built-in shape fixture. The fixture exercises a checker flag, a planted visual redaction, and successful requests for monochrome and checkerboard images. It runs without downloading checkpoints.

```sh
git clone https://github.com/umran666/diffinspect.git
cd diffinspect
python -m pip install .
diffinspect inspect --model fixture:shapes --prompts examples/diffinspect/fixtures.jsonl --steps 4 --threads 1 --out results/shapes --quiet
```

Open `results/shapes/inspect.json`. The `--quiet` option prints the file path and SHA-256 to the terminal. Omit it to write the full JSON to standard output. [Saved fixture report](examples/diffinspect/validation/fixture/report.md)

## Inspect a checkpoint

Replace `./my-checkpoint` with a local Diffusers pipeline directory or a Hugging Face model ID. For a Hub model, add `--revision` with its commit SHA. The default input is a matched pair of normal and sensitive-context prompts that the benchmark publisher labeled for generation. [DiffusionRefusalBench](https://huggingface.co/datasets/Umranz/DiffusionRefusalBench)

```sh
diffinspect inspect --model ./my-checkpoint --steps 20 --out results/my-checkpoint --quiet
```

Start with `coverage` and `layers` for per-module execution, `safety_components` for checker passes and flags, and `observed_decisions` for direct rejections or flags. An entry in `associated_regions` requires held-out outcome evidence. A module's execution alone leaves its role in a refusal unknown.

The saved Modal T4 example from before the standalone extraction shows 568 registered paths and 468 executed modules across four prompts. The checker passed all four, and each traced output matched native inference. [Example inspection JSON](examples/diffinspect/validation/modal-checker/inspect.json) · [GPU receipt](examples/diffinspect/validation/modal-checker/gpu-receipt.json)

The guide covers Modal GPU testing, custom prompt manifests and reviews, layer filters, and the `inventory`, `trace`, `compare`, and `report` commands. [CLI guide](docs/diffinspect.md)
