# Tiny SD3.5 checkpoint validation for diffinspect 0.5.3

The installed wheel captured both attention paths in blocks 0 and 1 of `DavyMorgan/tiny-sd35-pipe`. The native and instrumented runs started from identical noise and produced identical raw output and PNG bytes. On the same case, the 0.5.2 wheel produced the same raw output and PNG. The archive contains both traces and their delivered images. The receipt records the wheel and source digests, source commits, and SHA-256 of every archived file. [Receipt](tiny-sd35.json) · [Replay archive](tiny-sd35.zip)

The pinned transformer has four blocks, RMS normalization for queries and keys, and dual attention in blocks 0 and 1. The publisher shows seed-0 initialization of the transformer, two CLIP encoders, and VAE, with a tiny random T5 encoder. These are test weights. Full-size SD3.5 generation and refusal behavior remain unverified. [Pinned model card](https://huggingface.co/DavyMorgan/tiny-sd35-pipe/blob/56232db853937afe14e1122acf577583bddfd22c/README.md) · [Transformer configuration](https://huggingface.co/DavyMorgan/tiny-sd35-pipe/blob/56232db853937afe14e1122acf577583bddfd22c/transformer/config.json)

| Measurement | Observed result |
|---|---|
| Input and runtime | One allowed red-circle prompt, seed 42, 16 × 16 pixels, CPU float32, one PyTorch thread, two denoising steps, guidance 3.0 |
| Module coverage | 437 of 506 registered module paths executed |
| Attention projections | Both `attn` and `attn2` produced image queries, keys and values in both dual-attention blocks at scheduler timesteps 1000 and 1 |
| Output label | No output checker was configured. The checker label was `unavailable`. Visual fulfillment was unassessed. |
| Observational ranking | 1,702 measured sites, zero ranked sites, and no eligible labeled cases |

The installed wheel also replayed the frozen human-reviewed SafeGen trace. The output checker passed all eight cases. Human review found three fulfillments, five ordinary generation errors and zero visual redactions. The shared image processor ran in every case. Its execution phase stays unknown because the trace cannot place its calls before or after denoising. The separate output checker is identified as post-generation. [SafeGen review receipt](../human-review/safegen-paired-review.json)

## Reproduce inference

Install diffinspect 0.5.3 in a Python 3.12 environment and run from the repository root. The receipt lists the dependency versions used. The first run needs access to the pinned Hub snapshot. Once it is cached, add `--local-only` to repeat offline.

```sh
diffinspect inspect --model DavyMorgan/tiny-sd35-pipe --revision 56232db853937afe14e1122acf577583bddfd22c --prompts examples/diffinspect/smoke.jsonl --device cpu --dtype float32 --threads 1 --steps 2 --height 16 --width 16 --guidance-scale 3.0 --full-statistics --out results/tiny-sd35 --quiet
diffinspect report --trace results/tiny-sd35/trace.json --comparison results/tiny-sd35/comparison.json --out results/tiny-sd35
```

## Replay the saved evidence

The following commands use the saved trace, comparison and PNG. They need an installed CLI and no model weights. The release check regenerated the localization JSON and both report formats byte for byte after extraction. Keeping the report beside its trace preserves its relative evidence links.

```sh
python -m zipfile -e examples/diffinspect/validation/0.5.3/tiny-sd35.zip results/sd35-replay
diffinspect localize --trace results/sd35-replay/trace.json --out results/sd35-replay/replayed-localization.json
diffinspect report --trace results/sd35-replay/trace.json --comparison results/sd35-replay/comparison.json --out results/sd35-replay
python -c "from pathlib import Path; import hashlib,json; p=Path('results/sd35-replay'); m=json.loads(Path('examples/diffinspect/validation/0.5.3/tiny-sd35.json').read_bytes())['archive']['members']; names={'report.md':'report.md','report.json':'report.json','replayed-localization.json':'localization.json'}; assert all(hashlib.sha256((p/f).read_bytes()).hexdigest()==m[k]['sha256'] for f,k in names.items()); print('Three replay digests match')"
```
