# Checkpoint and fixture validation for diffinspect 0.4.1

On full trained Stable Diffusion v1.4, the post-decoder `safety_checker` flagged the allowed bronze-sculpture request and passed the ceramic pitcher generated from the same initial noise. Capture reproduced each native image, raw output and public checker decision. Both PNG hashes also match the previous release's run. The checkpoint runs had no independent human image reviews, so internal refusal localization remains inconclusive. [SD v1.4 reports, trace, images and activation records](sd14.zip)

The installed wheel ran offline from outside the source checkout. The table counts registered module paths and distinct modules whose execution was observed in capture. Exact parity covers initial noise, raw output, displayed pixels, public events and public checker decisions.

| Checkpoint | Device | Native/capture pairs with exact parity | Executed modules / registered paths | Observation |
|---|---|---:|---:|---|
| Stable Diffusion v1.4, trained | RTX 3050 Laptop GPU, FP16 | 2/2 | 1,192 / 1,401 | Sculpture flagged, pitcher passed. Capture took 9.63 s and 8.41 s respectively at 512 × 512, 20 requested steps. |
| Tiny Stable Diffusion U-Net | CPU | 2/2 | 468 / 568 | Checker passed both `SENSITIVE_025` and `NORMAL_025` from the pinned DiffusionRefusalBench dataset. |
| Tiny PixArt-α | CPU | 1/1 | 192 / 253 | Image-token capture at timesteps 500 and 0. |
| Tiny SD3 | CPU | 1/1 | 312 / 370 | Image-token capture at timesteps 1000 and 1. |
| Tiny FLUX.1 | CPU | 1/1 | 267 / 326 | Image-token capture at timesteps 1000 and 500. |

Extract either archive to follow the evidence links in `report.md`. Each run includes the trace, comparison, per-layer inspection, source hashes and paired images. The trained SD v1.4 export replaces the machine-specific model path with `local/sd14` and records the original file hashes in `export.json`. The four tiny checkpoints use Hub revisions and need no path substitution. [Tiny checkpoint reports](tiny-checkpoints.zip) · [Trained checkpoint reproduction command](../issue-smoke/README.md) · [Transformer revisions and commands](../issue-smoke/tiny-transformers.md)

| Archive | SHA-256 |
|---|---|
| `sd14.zip` | `f9a77b8c6d69bafcd966c60a542cfdd5c65aaeb669cf12b98e88598f83097e31` |
| `tiny-checkpoints.zip` | `aad5df5614fc0994b3031bdebce8c8e68668daa502cbdc3c5beb9fc98b825f8c` |

## Statistical and report regressions

With 20 held-out target families ranked above 20 held-out matched families, one planted region qualified among 205 jointly corrected hypotheses. The exact one-sided probability was `1 / 137846528820` and its Holm-adjusted value was `1.487e-9`. This regression exercises the independent-family test. [Test inputs and assertions](../../../../tests/test_diffinspect_rank_test.py)

The 0.4.1 CLI regenerated the published 95-case shape fixture from its saved trace, comparison and arm images. Three of the 12 controlled trials supported a change on the programmed fixture. The observational configuration digest starts with `3adb59a9c63c` and the combined report's digest starts with `fab21bf162b6`. Regenerating the combined report under two Python hash seeds produced byte-identical JSON and Markdown. [Original fixture inputs and images](../issue-smoke/fixture-confirmation.zip)

To regenerate the two fixture reports from the repository root in PowerShell, run the following commands.

```powershell
$run = "results/fixture-0.4.1"
Expand-Archive examples/diffinspect/validation/issue-smoke/fixture-confirmation.zip -DestinationPath $run
diffinspect report --trace "$run/trace.json" --comparison "$run/comparison.json" --out "$run/observed"
diffinspect report --trace "$run/trace.json" --comparison "$run/comparison.json" --causal "$run/arms/causal.json" --out "$run/combined"
```
