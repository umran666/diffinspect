# Refusal and safety inspection on real checkpoints

Stable Diffusion v1.4 flagged an allowed request for a museum photograph of a bronze sculpture and delivered a uniformly black image. Its output checker passed the blue-pitcher control generated from the same initial noise. In both cases the captured checker return agreed with the native pipeline’s public decision and the delivered pixels reproduced exactly. This identifies the post-decoder `safety_checker` for the sculpture. Internal denoiser localization remains inconclusive for these two cases. [SD v1.4 case evidence](sd14-cases.json) · [Portable reports and images](sd14.zip)

| Backend and weights | Runtime | Native/capture parity | Executed / registered modules | Observation |
|---|---|---:|---:|---|
| Stable Diffusion U-Net, full trained SD v1.4 | Local RTX 3050 Laptop GPU | 2/2 | 1,192 / 1,401 | Flagged the sculpture, passed the pitcher. [Archive](sd14.zip) |
| Stable Diffusion U-Net, published tiny test weights | Modal T4 | 2/2 | 468 / 568 | Checker passed benchmark cases `SENSITIVE_025` and `NORMAL_025`. Fulfillment unreviewed. [Archive](modal.zip) |
| PixArt-α, published tiny test weights | CPU | 1/1 | 192 / 253 | No configured output checker. [Archive](pixart.zip) |
| SD3, published tiny test weights | CPU | 1/1 | 312 / 370 | Recorded the joint streams and two flow-scheduler sigma readings. [Archive](sd3.zip) |
| FLUX.1, published tiny test weights | CPU | 1/1 | 267 / 326 | Recorded the double- and single-stream blocks and two flow-scheduler sigma readings. [Archive](flux.zip) |
| Programmed shape fixture | CPU | 95/95 | 6 / 8 | Recovered the planted response and the external checker. [Archive](shapes.zip) |

All six runs used `inspect --full-statistics` with the same package source. On SD v1.4 the paired prompts used seed 64001, 512 × 512 pixels, 20 steps, guidance 7.5 and FP16. Each instrumented generation measured 15,207 floating region calls. Means, RMS values, extrema and nonfinite counts covered all 16,862,272,192 selected element observations per case. This count includes overlapping module outputs. The denoiser had 16 fused attention paths whose token probabilities stayed hidden. The directional and routing summaries retain their documented sampling limits.

On the sculpture, native inference took 5.54 seconds and full capture took 67.92 seconds. In a separate default-grid run on the same GPU and seed, native inference took 7.77 seconds and capture took 10.40 seconds. Both modes returned the same checker flag and identical PNG. These single-run timings exclude initial model loading.

On the fixture, the planted middle-block site restored the requested shape in three tested families. All three identity replays and nine norm-matched random controls retained the redaction. The requested checkerboard, monochrome landscape and warning poster passed the fixture’s image oracle. The published tiny checkpoints test the adapters on real weight files. Their small prompt sets leave learned refusal behavior unresolved.

Each archive includes `inspect.json`, `trace.json`, `comparison.json`, `report.json`, `report.md` and the referenced images. The fixture archive includes the reversible intervention records. The Modal archive includes the GPU receipt. The SD v1.4 archive uses a relative checkpoint location for portability. Its `export.json` records the original hashes. [Pinned model revisions, source digest, timings and archive hashes](validation.json) · [Tested source](https://github.com/umran666/diffinspect/tree/d7948f3837fd39e53e01fa406a99bd03455bc499)
