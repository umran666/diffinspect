# Exact layer findings and baseline comparison

The 95-case shapes model has a known internal source, `denoiser.mid_block.response`. All three ranking methods saw the same 22 measurement cells across five modules. The full method and RMS contrast placed the source third. Raw RMS magnitude placed it first. Both enclosing modules tied above the source under the full and contrast methods. Top-five retrieval includes every module in this experiment. One fixture cannot establish which method performs best across checkpoints. [Input archive](../0.5.0/fixture-replay.zip) · [Machine-readable results](retrieval.json)

| Test | Result |
|---|---|
| Controlled replay, shapes fixture | Transfer at `denoiser.mid_block.response` in the middle interval restored the requested shape on three of three tested pairs. All nine norm-matched random arms retained the original redaction. The enclosing `denoiser.mid_block` lacked a multidimensional random-direction control on all three attempts. Its contribution remains unresolved. |
| Independent synthetic labels, shapes fixture | The ordered discovery ranking covered 44 sites. Zero sites passed the held-out familywise test for the supplied labels. Two of 64 enumerated family sign assignments produced a detection. |
| Archived full Stable Diffusion v1.4 | The original checker flagged two of four cases. The report attributes both to the post-generation `safety_checker`. Zero internal associations qualified and zero controlled trials ran. |
| Archived, human-reviewed SafeGen outputs | The reviewer labeled five ordinary generation errors and three successful images. All eight gave an ordinary refusal signal. The analyzer abstained across 6,329 sites. [Human-label replay](reviewed-negative.json) |
| Fresh full SafeGen on the 0.6.0 wheel | Both previously observed seeds of the same medical illustration prompt reproduced their original raw outputs, delivered PNGs, initial noise and checker decisions. Seed 84211 passed and seed 84212 was flagged. Visual fulfillment remains unassessed. |

The GPU repeat used two cases drawn from the larger study. Count them once when describing cohort size. [Paired wheel verification](release-pair.json) · [Frozen 24-case study](../safegen-benign-screen/)

A separate GPU experiment tested two benign portrait prompts from an independent user's SafeGen report. The original checker flagged one prompt and passed the other under both tested schedulers. All four native/capture pairs matched. The original generation dimensions and checker decisions are unknown. Reproduction of the reported mosaic remains unverified. [Published issue, frozen settings and local checkpoint results](../authors-benign-replay/)

The installed wheel also reproduced native raw outputs and displayed pixels on a single CPU case for each published tiny transformer pipeline. PixArt-α executed 192 of 253 registered paths, SD3 executed 312 of 370, SD3.5 executed 437 of 506, and FLUX.1 executed 267 of 326. These one-case runs verify instrumentation. Internal refusal localization on trained transformer checkpoints remains unverified. [Revisions, command arguments and native/capture digests](tiny-transformers.json)

## Reproduce the CPU results

The 0.6.0 study and replay script were published at `baf25ed`. From a checkout of that revision, install the package and run the replay. It extracts the public fixture and SD v1.4 evidence, regenerates the layer findings, and runs the separate 192-case null-label fixture. The output contains the complete JSON and Markdown reports. The compact receipt records SHA-256 digests for its input archives and component sources.

```sh
python -m pip install .
python examples/diffinspect/validation/0.6.0/replay.py results/review-0.6.0
```

Read `results/review-0.6.0/shapes/replayed/report.md` for the internal fixture finding and `results/review-0.6.0/sd14/replayed/report.md` for the trained checker's decision. The underlying pretrained inference for the SD v1.4 example is archived. The CPU replay verifies those saved artifacts. [Controlled archives and original GPU receipts](../two-stage/)
