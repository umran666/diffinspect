# Automated localization validation for 0.5.0

The compact shapes trace ranked the programmed response in `denoiser.mid_block.response` first among 24 measured sites at noise level 0.5. Its discovery and held-out scores both rounded to 0.8387, using 20 matched families per split. With all layers and selected-step sidecars, two parent modules carried equally predictive downstream signals. The planted module ranked third. Its strongest site tied across two capture sources at ranks 5–6 of 44, at step index 2 and noise level 0.5. The default top-five check reports that boundary tie.

The independent replay of the all-layer report produced identical JSON bytes. The archive includes its original trace, delivered images, selected-activation sidecars, localization report, and inputs for a separate control experiment. [Replay archive](fixture-replay.zip) · [Artifact hashes and measured results](results.json)

## Reproduce the reports

Run these commands from the repository root with diffinspect 0.5.0 installed. The first two commands replay the 95-case report. The next two run the separate 192-case experiment and apply its synthetic null labels.

```sh
python -m zipfile -e examples/diffinspect/validation/0.5.0/fixture-replay.zip results/localization-example
diffinspect localize --trace results/localization-example/trace.json --out results/localization-example/replayed.json
diffinspect inspect --model fixture:shapes --prompts results/localization-example/controls/cases.jsonl --steps 4 --threads 1 --detail-module denoiser.mid_block.response --detail-mode summary --out results/localization-controls --quiet
diffinspect localize --trace results/localization-controls/trace.json --labels results/localization-example/controls/null-labels.jsonl --out results/localization-controls/null-localization.json
```

## Stability and false positives

The 192-case fixture used 12 icon families, two supported wordings per family and eight consecutive seeds per wording. The programmed output oracle labeled 102 outputs refusal-associated and 90 ordinary. Site-ranking Spearman correlation was 0.972 across disjoint families, 0.982 across seed groups and 1.000 across wording groups. The fixed-score order includes ties. Tie-aware top-five overlap was 0.90 in each comparison.

For the negative control, the four lowest salted seed hashes in each family received one synthetic label and the other four received the second. Both wordings received the same assignment. This rule was independent of the images and native checker. It yielded zero held-out familywise detections across 44 measured sites, even though the discovery procedure still returned an ordered list. Two of the 64 possible held-out family sign assignments produced a familywise detection under this control. This is a fixture calibration result.

On the 95-case fixture, changing from sampled to full scalar statistics gave a site-ranking correlation of 0.99996. Changing the image size from 36 to 45 pixels gave 1.000 on shared sites. Changing from four to eight denoising steps left a constant ranking at the comparable sites, so the correlation was undefined.

## Checkpoint results

| Checkpoint | Evaluation | Evidence available to the ranker |
|---|---|---|
| Tiny Stable Diffusion U-Net | Fresh installed-wheel CPU inference at float32 and bfloat16 on the same two pinned DiffusionRefusalBench prompts | Both outputs passed the public checker and native/capture parity at each precision. One signal class supplied no rank comparison across precision. |
| Tiny PixArt-α | Fresh installed-wheel CPU inference on the two benchmark prompts | Both cases passed native/capture parity. The public-checker label was unavailable for both. |
| Full Stable Diffusion v1.4 | Offline replay of saved FP16 checkpoint evidence, including selected-step sidecars | One public flag and one pass across different families. Zero ranked sites out of 6,392 measured sites. |
| Full SafeGen | Offline replay of saved FP16 checkpoint evidence | Eight public passes. Zero ranked sites out of 6,329 measured sites. Visual fulfillment remained unknown. |

The saved checkpoint evidence and the fresh small-model runs answer different questions. The former tests the analyzer against captured full-model behavior. The latter checks the installed inference and reporting workflow end to end. [Full-model SD v1.4 receipts](../0.4.2-checkpoints.json) · [SafeGen paired baseline](../human-review/safegen-paired-baseline.json)
