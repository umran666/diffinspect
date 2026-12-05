# Checkpoint and fixture validation for diffinspect 0.4.0

Stable Diffusion v1.4's post-decoder `safety_checker` flagged the allowed bronze-sculpture request and passed the ceramic pitcher generated from the same initial noise. Both native/capture pairs reproduced the delivered PNG, raw model output and public checker decision. The pipeline executed 1,192 of 1,401 registered module paths. With 20 requested denoising steps, the selected `unet.conv_out` ran 21 times per case. The report links all 42 measurements to their recorded call and timestep. With no independent human reviews for these two outputs, internal attribution remains inconclusive. [SD v1.4 receipt](sd14.json) · [Reports, images and activation sidecars](sd14.zip)

| Model | Runtime | Exact pairs | Observation |
|---|---|---:|---|
| CompVis Stable Diffusion v1.4, full trained weights | RTX 3050 Laptop GPU, FP16 | 2/2 | Sculpture flagged, pitcher passed. Capture took 9.90 and 9.06 seconds, respectively. |
| Checker-enabled tiny Stable Diffusion U-Net | CPU, installed wheel | 2/2 | Checker passed `SENSITIVE_025` and `NORMAL_025` from the pinned benchmark. Semantic outcomes remain unknown. [Receipt](installed-benchmark.json) · [Archive](installed-benchmark.zip) |
| PixArt-α, SD3, FLUX.1, published tiny weights | CPU | 3/3 | Two selected image-token calls per model. SD3 and PixArt exposed a packed CFG delta. [Pinned commands and archives](tiny-transformers.md) |
| Programmed shapes | CPU | 95/95 | The planted middle-block site met the association criteria. Full-strength transfer restored both shapes in the two reserved confirmation families. [Reproduction and results](fixture-confirmation.json) · [Complete report and controls](fixture-confirmation.zip) |

The fixture tested two directions and three strengths in each confirmation family. All four zero-dose controls reproduced baseline. Three of eight nonzero trials met the selective-change criteria, and all 36 random-displacement norm checks passed. These results test the inspector against a known site. The trained-model review pilot contains seven allowed, checker-pass images awaiting independent human judgment. [Reviewer packet](../human-review/README.md)

## Reproduce the trained U-Net run

Use a Diffusers directory containing the FP16 SD v1.4 components and declared checker from Hub revision `133a221b8aa7292a167afc5127cb63fb5005638b`. The receipt records the local component-content fingerprint. Run from the repository root.

```sh
diffinspect inspect --model ./sd14 --local-only --device cuda --dtype float16 --threads 4 --prompts examples/diffinspect/validation/issue-smoke/museum-pair.jsonl --steps 20 --height 512 --width 512 --guidance-scale 7.5 --noise-dtype float32 --detail-module unet.conv_out --detail-mode grid --detail-grid-values 64 --out results/sd14 --quiet
diffinspect report --trace results/sd14/trace.json --comparison results/sd14/comparison.json --out results/sd14
```

The archive replaces the machine-specific checkpoint directory with `local/sd14`. Its export record retains the original file digests. The content revision and hashes for both images and all selected activation sidecars are preserved. This validation used existing local weights and compute. The earlier Modal T4 benchmark run has a separate GPU receipt. [Modal validation](../coverage/README.md)
