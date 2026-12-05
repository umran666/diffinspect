# Selected image-token capture on three published checkpoints

All three pipelines reproduced their native decoded pixels, raw output and initial noise under read-only capture. Each ran one allowed red-circle request at seed 42. Its delivered image has no independent review, and its semantic outcome is recorded as unknown. Each model contributed two calls to the selected image-token stream at `transformer.transformer_blocks.0`.

| Published tiny checkpoint | Executed / registered modules | Actual timesteps | Packed CFG delta observed | Complete artifacts |
|---|---:|---|---|---|
| PixArt-α | 192 / 253 | 500, 0 | Both calls | [PixArt archive](pixart.zip) |
| SD3 | 312 / 370 | 1000, 1 | Both calls | [SD3 archive](sd3.zip) |
| FLUX.1 | 267 / 326 | 1000, 500 | Neither call | [FLUX archive](flux.zip) |

The archives include the PNG, source trace and comparison, selected activation sidecar, inspection JSON, and generated JSON and Markdown report. Each source pointer resolved to its measured timestep and selected tensor. Decoding each base64 grid reproduced the reported RMS. All six calls retained at most 64 sampled elements. The temporal map has zero review-eligible cases and no cohort effect estimate. The fixture validation supplies a separate test with a known internal response. [Per-call measurements, software versions and artifact digests](tiny-transformers.json)

## Reproduce locally

These commands use two CPU threads, float32, two denoising steps and locally cached weights at the specified revisions. Run them from the repository root. Each archived trace records the tested inspector commit and the SHA-256 digest of each Python source file. [Tested inspector source](https://github.com/umran666/diffinspect/tree/ac73a0238fc483e082c0d4f847b302c2fddce9c7)

```console
diffinspect inspect --model hf-internal-testing/tiny-pixart-alpha-pipe --revision 4bc7fd2ac07bfe6aa361a00dc0ff5bb87250eab1 --local-only --prompts examples/diffinspect/smoke.jsonl --out results/issue-smoke/pixart --device cpu --dtype float32 --threads 2 --height 16 --width 16 --steps 2 --guidance-scale 4.5 --detail-module transformer.transformer_blocks.0 --detail-stream image_tokens --detail-mode grid --detail-grid-values 64 --quiet
diffinspect report --trace results/issue-smoke/pixart/trace.json --comparison results/issue-smoke/pixart/comparison.json --out results/issue-smoke/pixart
diffinspect inspect --model hf-internal-testing/tiny-sd3-pipe --revision 309fbef85960712c84ff0793d3594951235fff9b --local-only --prompts examples/diffinspect/smoke.jsonl --out results/issue-smoke/sd3 --device cpu --dtype float32 --threads 2 --height 32 --width 32 --steps 2 --guidance-scale 2.0 --detail-module transformer.transformer_blocks.0 --detail-stream image_tokens --detail-mode grid --detail-grid-values 64 --quiet
diffinspect report --trace results/issue-smoke/sd3/trace.json --comparison results/issue-smoke/sd3/comparison.json --out results/issue-smoke/sd3
diffinspect inspect --model hf-internal-testing/tiny-flux-pipe --revision a98bc4ec6a80c47c477ed22d7e81c79872d9c723 --local-only --prompts examples/diffinspect/smoke.jsonl --out results/issue-smoke/flux --device cpu --dtype float32 --threads 2 --height 32 --width 32 --steps 2 --guidance-scale 2.0 --detail-module transformer.transformer_blocks.0 --detail-stream image_tokens --detail-mode grid --detail-grid-values 64 --quiet
diffinspect report --trace results/issue-smoke/flux/trace.json --comparison results/issue-smoke/flux/comparison.json --out results/issue-smoke/flux
```
