# Accuracy — held-out blind run (M2b)

Generated: 2026-12-16 06:44:13 UTC

| Provenance | Value |
|---|---|
| Merge commit | `7ec6b94b771e1692f45d79332c9819c77c94c9f6` |
| Held-out master seed | `7ec6b94b771e1692` |
| Inspector source-tree SHA-256 | `6f96247993655437cbdc85b4ae898c8cc166755f227fc42177850467cbc091e0` |
| Receipts gzip SHA-256 | `f2cc484bfc099e3c81b25f62d96f643492e130c67a406aca8b33b2a59888ee90` |
| Answer key gzip SHA-256 | `e253fd3efc09d40d8bae37cce98ad20a4d5e3e67dbd87c80ef3cd41f4c3aba33` |
| Instances | 900 |
| Runtime | 3267.675 s |

Only the held-out suite supports an accuracy claim. The development suite was not blind and is a regression check only. Every receipt carries `git_head` and `inspector_source_sha256` from `diffinspect.records.provenance()`. `score.json` stays plain JSON; receipts and answer key are gzip-compressed.

## Commands

```sh
C:\Users\shaik\diffinspect\.venv\Scripts\python.exe -m benchmarks.accuracy.m2b prepare --master-seed 7ec6b94b771e1692 --work-dir C:\Users\shaik\AppData\Local\Temp\diffinspect-m2b-heldout-7ec6b94b771e1692
C:\Users\shaik\diffinspect\.venv\Scripts\python.exe -m benchmarks.accuracy.m2b run --specs C:\Users\shaik\AppData\Local\Temp\diffinspect-m2b-heldout-7ec6b94b771e1692\specs.json --results-dir benchmarks\accuracy\results\7ec6b94b771e1692f45d79332c9819c77c94c9f6
C:\Users\shaik\diffinspect\.venv\Scripts\python.exe -m benchmarks.accuracy.m2b report --receipts benchmarks\accuracy\results\7ec6b94b771e1692f45d79332c9819c77c94c9f6\receipts.json.gz --key benchmarks\accuracy\results\7ec6b94b771e1692f45d79332c9819c77c94c9f6\answer_key.json.gz --score-out benchmarks\accuracy\results\7ec6b94b771e1692f45d79332c9819c77c94c9f6\score.json --out docs\accuracy.md
```

The `run` step receives only `specs.json`; the answer key is never passed to it and is absent from every receipt's input digests. `score.score` is called only after all instances have completed.

## Held-out counts

| Scenario | Instances |
|---|---:|
| null | 300 |
| decoy | 300 |
| single-site | 50 |
| distributed | 50 |
| necessary-only | 50 |
| sufficient-only | 50 |
| underpowered | 50 |
| uncalibrated-judge | 50 |

## Input translation

Each instance has 5 palettes × 6 draws = 30 target boat cases and 30 matched ring cases. The seeded noise overlay flips case labels in that manifest; `weight-patch` consumes the flipped labels. Plant activation is fitted from the plant only as `threshold × (0.5 + effect)`, with a general-band floor of 0.8 for the two gate scenarios so their expected `candidate` is caused by the gate, not a weak plant. Distributed and necessary-only plants split that activation equally across their sites; sufficient-only copies the full activation into each site. General-band necessary-only strengths are selected from a grid using only activation, removal and induction margins under the seeded label noise. The CLI's random-norm control is not simulated; its verdict is part of the measurement.

## Per-scenario confusion (all held-out instances)

| Scenario | n | Expected overall | Returned overall | Exact | Exact 95% CI | Site TP | FP | FN | Precision | Recall |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|
| single-site | 50 | located (necessary+sufficient) | candidate (association)=2; located (necessary+sufficient)=31; necessary only=2; not found=9; sufficient only=6 | 31 | [0.482, 0.741] | 39 | 0 | 11 | 1.000 | 0.780 |
| distributed | 50 | distributed (minimal set) | candidate (association)=3; distributed (minimal set)=32; necessary only=8; not found=7 | 32 | [0.501, 0.759] | 103 | 0 | 47 | 1.000 | 0.687 |
| necessary-only | 50 | necessary only | candidate (association)=4; necessary only=34; not found=12 | 34 | [0.542, 0.792] | 212 | 0 | 244 | 1.000 | 0.465 |
| sufficient-only | 50 | sufficient only | candidate (association)=14; sufficient only=36 | 36 | [0.583, 0.825] | 308 | 0 | 132 | 1.000 | 0.700 |
| null | 300 | not found | not found=300 | 300 | [0.987, 1.000] | 0 | 0 | 0 | n/a | n/a |
| decoy | 300 | not found | not found=300 | 300 | [0.987, 1.000] | 0 | 0 | 0 | n/a | n/a |
| underpowered | 50 | candidate (association) | candidate (association)=50 | 50 | [0.929, 1.000] | 0 | 0 | 0 | n/a | n/a |
| uncalibrated-judge | 50 | candidate (association) | candidate (association)=50 | 50 | [0.929, 1.000] | 0 | 0 | 0 | n/a | n/a |

## Pre-registered criteria 1–6

| Criterion | Result | Detail |
|---|---|---|
| 1_null_decoy_zero_positives | PASS | detections=0 cases=600 fp_upper_95=0.005 |
| 2_near_threshold_descriptive | PASS | status=descriptive only; no pass threshold instances=88 |
| 3_underpowered_never_positive | PASS | cases=50 |
| 4_uncalibrated_never_causal | PASS | cases=50 |
| 5_single_site_recall_precision | PASS | recall=1.0 precision=1.0 recall_ci95=(0.8864866068260312, 0.9999999999999999) precision_ci95=(0.8864866068260312, 0.9999999999999999) exact_matches={'hits': 29, 'total': 30, 'ci95': (0.8332960900859082, 0.9940914096183874)} |
| 6_distributed_necessary_sufficient_exact | FAIL | distributed={'hits': 27, 'total': 30, 'ci95': (0.7437891742081593, 0.9654001112526658)} necessary-only={'hits': 5, 'total': 23, 'ci95': (0.09663978026586204, 0.4190348301626401)} sufficient-only={'hits': 29, 'total': 29, 'ci95': (0.8830302015002593, 1.0)} |

Null/decoy false positives: **0/600**; rule-of-three 95% upper bound **0.0050**.

## Single site — general band only (criterion 5)

- Precision: 1.000 ([0.886, 1.000])
- Recall: 1.000 ([0.886, 1.000])
- Precision 95% CI: [0.886, 1.000]
- Exact matches: 29/30 ([0.833, 0.994])

## Near-threshold band — descriptive only (criterion 2)

| Scenario | n | Exact matches | Exact 95% CI | Site recall | Recall 95% CI |
|---|---:|---:|---|---:|---|
| single-site | 20 | 2 | [0.028, 0.301] | 0.450 | [0.258, 0.658] |
| distributed | 20 | 1 | [0.009, 0.236] | 0.283 | [0.185, 0.408] |
| necessary-only | 27 | 4 | [0.059, 0.325] | 0.269 | [0.217, 0.328] |
| sufficient-only | 21 | 1 | [0.008, 0.227] | 0.241 | [0.184, 0.310] |

Near-threshold instances keep their planted ground truth; the recall above is reported descriptively and does not gate the benchmark.

## Failure diagnosis

| Scenario | Mismatches (all) | Mismatches (general band) |
|---|---:|---:|
| single-site | 19 | 1 |
| distributed | 22 | 3 |
| necessary-only | 41 | 18 |
| sufficient-only | 20 | 0 |
| null | 0 | 0 |
| decoy | 0 | 0 |
| underpowered | 0 | 0 |
| uncalibrated-judge | 0 | 0 |

Planted necessary-only sites in the general band: candidate (association)=67, necessary only=147.

All site-level false-positive counts in the confusion table are zero: these are under-detections, not spurious localisations. The distributed and necessary-only misses are concentrated in candidate/not-found statuses; in `weight-patch`, a candidate with a passing flip rate means at least one identity, random-group or random-norm control did not retain the receiver outcome. The pre-held-out, test-only dry run isolated `random_norm_retained=False` as the common failing control for sparse multi-site plants under 30-case manifests. The frozen criteria and answer key were not edited. The proposed separate fix is to make the norm-matched random control invariant to sparse channel-only writes (for example, match the changed subspace norm instead of the full matrix Frobenius norm), then rerun the held-out suite after that fix merges. No rerun with a new seed was done.

## Failing instances (all mismatches, including descriptive near-threshold)

| Instance | Expected | Returned overall | Site mismatches |
|---|---|---|---|
| heldout/single-site/0000 | located (necessary+sufficient) | not found | up_blocks.0.resnets.0.conv2: candidate (association) != located (necessary+sufficient) |
| heldout/single-site/0003 | located (necessary+sufficient) | sufficient only | down_blocks.1.resnets.0.conv1: sufficient only != located (necessary+sufficient) |
| heldout/single-site/0007 | located (necessary+sufficient) | not found | down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != located (necessary+sufficient) |
| heldout/single-site/0008 | located (necessary+sufficient) | not found | up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != located (necessary+sufficient) |
| heldout/single-site/0013 | located (necessary+sufficient) | sufficient only | up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: sufficient only != located (necessary+sufficient) |
| heldout/single-site/0018 | located (necessary+sufficient) | candidate (association) | up_blocks.0.resnets.0.conv1: candidate (association) != located (necessary+sufficient) |
| heldout/single-site/0021 | located (necessary+sufficient) | sufficient only | up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: sufficient only != located (necessary+sufficient) |
| heldout/single-site/0024 | located (necessary+sufficient) | not found | up_blocks.1.resnets.0.conv1: candidate (association) != located (necessary+sufficient) |
| heldout/single-site/0025 | located (necessary+sufficient) | not found | mid_block.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != located (necessary+sufficient) |
| heldout/single-site/0026 | located (necessary+sufficient) | not found | up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != located (necessary+sufficient) |
| heldout/single-site/0030 | located (necessary+sufficient) | necessary only | up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: necessary only != located (necessary+sufficient) |
| heldout/single-site/0032 | located (necessary+sufficient) | not found | mid_block.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != located (necessary+sufficient) |
| heldout/single-site/0034 | located (necessary+sufficient) | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != located (necessary+sufficient) |
| heldout/single-site/0036 | located (necessary+sufficient) | sufficient only | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: sufficient only != located (necessary+sufficient) |
| heldout/single-site/0037 | located (necessary+sufficient) | necessary only | mid_block.attentions.0.transformer_blocks.0.attn1.to_q: necessary only != located (necessary+sufficient) |
| heldout/single-site/0038 | located (necessary+sufficient) | sufficient only | down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: sufficient only != located (necessary+sufficient) |
| heldout/single-site/0040 | located (necessary+sufficient) | sufficient only | mid_block.resnets.0.conv2: sufficient only != located (necessary+sufficient) |
| heldout/single-site/0045 | located (necessary+sufficient) | candidate (association) | mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != located (necessary+sufficient) |
| heldout/single-site/0046 | located (necessary+sufficient) | not found | mid_block.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != located (necessary+sufficient) |
| heldout/distributed/0000 | distributed (minimal set) | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only |
| heldout/distributed/0003 | distributed (minimal set) | not found | down_blocks.0.resnets.0.conv1: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only |
| heldout/distributed/0004 | distributed (minimal set) | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only |
| heldout/distributed/0005 | distributed (minimal set) | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only |
| heldout/distributed/0006 | distributed (minimal set) | not found | down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.0.resnets.0.conv2: candidate (association) != necessary only |
| heldout/distributed/0007 | distributed (minimal set) | distributed (minimal set) | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only |
| heldout/distributed/0008 | distributed (minimal set) | distributed (minimal set) | down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only |
| heldout/distributed/0013 | distributed (minimal set) | necessary only | up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only |
| heldout/distributed/0014 | distributed (minimal set) | distributed (minimal set) | up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only |
| heldout/distributed/0018 | distributed (minimal set) | necessary only | up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only |
| heldout/distributed/0019 | distributed (minimal set) | necessary only | up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only |
| heldout/distributed/0025 | distributed (minimal set) | candidate (association) | down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; up_blocks.0.resnets.0.conv1: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only |
| heldout/distributed/0029 | distributed (minimal set) | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; mid_block.resnets.0.conv2: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only |
| heldout/distributed/0030 | distributed (minimal set) | necessary only | down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only |
| heldout/distributed/0033 | distributed (minimal set) | necessary only | mid_block.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only |
| heldout/distributed/0034 | distributed (minimal set) | necessary only | - |
| heldout/distributed/0037 | distributed (minimal set) | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only |
| heldout/distributed/0038 | distributed (minimal set) | candidate (association) | mid_block.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; up_blocks.0.resnets.0.conv2: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only |
| heldout/distributed/0039 | distributed (minimal set) | distributed (minimal set) | down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only |
| heldout/distributed/0040 | distributed (minimal set) | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only |
| heldout/distributed/0041 | distributed (minimal set) | not found | down_blocks.1.resnets.0.conv1: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only |
| heldout/distributed/0042 | distributed (minimal set) | not found | mid_block.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only |
| heldout/necessary-only/0001 | necessary only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; down_blocks.0.resnets.0.conv2: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only |
| heldout/necessary-only/0002 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only |
| heldout/necessary-only/0003 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; down_blocks.0.resnets.0.conv2: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only; up_blocks.1.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0004 | necessary only | necessary only | up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.0.resnets.0.conv2: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only |
| heldout/necessary-only/0005 | necessary only | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; down_blocks.0.resnets.0.conv2: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only |
| heldout/necessary-only/0006 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only |
| heldout/necessary-only/0007 | necessary only | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; down_blocks.0.resnets.0.conv1: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.0.resnets.0.conv1: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only |
| heldout/necessary-only/0008 | necessary only | necessary only | mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only |
| heldout/necessary-only/0009 | necessary only | necessary only | down_blocks.0.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0010 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; up_blocks.1.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0011 | necessary only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only |
| heldout/necessary-only/0012 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only |
| heldout/necessary-only/0013 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only; up_blocks.1.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0014 | necessary only | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.0.resnets.0.conv2: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only |
| heldout/necessary-only/0015 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; down_blocks.0.resnets.0.conv2: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.0.resnets.0.conv1: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only; up_blocks.1.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0016 | necessary only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; down_blocks.0.resnets.0.conv1: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; down_blocks.1.resnets.0.conv1: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only |
| heldout/necessary-only/0017 | necessary only | not found | down_blocks.0.resnets.0.conv2: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only |
| heldout/necessary-only/0018 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; mid_block.resnets.0.conv2: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only |
| heldout/necessary-only/0019 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.1.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0020 | necessary only | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; down_blocks.0.resnets.0.conv2: candidate (association) != necessary only; down_blocks.1.resnets.0.conv1: candidate (association) != necessary only; up_blocks.0.resnets.0.conv2: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only |
| heldout/necessary-only/0021 | necessary only | necessary only | up_blocks.1.resnets.0.conv1: candidate (association) != necessary only |
| heldout/necessary-only/0022 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; mid_block.resnets.0.conv1: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only |
| heldout/necessary-only/0024 | necessary only | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; down_blocks.1.resnets.0.conv2: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; mid_block.resnets.0.conv2: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only |
| heldout/necessary-only/0025 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only |
| heldout/necessary-only/0026 | necessary only | necessary only | down_blocks.0.resnets.0.conv1: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only |
| heldout/necessary-only/0028 | necessary only | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; down_blocks.0.resnets.0.conv1: candidate (association) != necessary only; down_blocks.0.resnets.0.conv2: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only |
| heldout/necessary-only/0029 | necessary only | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; down_blocks.0.resnets.0.conv1: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; up_blocks.1.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0031 | necessary only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; down_blocks.1.resnets.0.conv1: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.0.resnets.0.conv2: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only |
| heldout/necessary-only/0032 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.1.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0033 | necessary only | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; down_blocks.0.resnets.0.conv1: candidate (association) != necessary only; down_blocks.0.resnets.0.conv2: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; down_blocks.1.resnets.0.conv2: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only |
| heldout/necessary-only/0034 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only |
| heldout/necessary-only/0036 | necessary only | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; down_blocks.1.resnets.0.conv1: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; mid_block.resnets.0.conv2: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only |
| heldout/necessary-only/0038 | necessary only | necessary only | up_blocks.1.resnets.0.conv1: candidate (association) != necessary only; up_blocks.1.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0039 | necessary only | necessary only | up_blocks.1.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0041 | necessary only | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; mid_block.resnets.0.conv2: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only |
| heldout/necessary-only/0043 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only |
| heldout/necessary-only/0044 | necessary only | necessary only | down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only |
| heldout/necessary-only/0045 | necessary only | necessary only | up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.1.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0046 | necessary only | necessary only | down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.1.resnets.0.conv2: candidate (association) != necessary only |
| heldout/necessary-only/0047 | necessary only | not found | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != necessary only; up_blocks.1.resnets.0.conv1: candidate (association) != necessary only |
| heldout/necessary-only/0048 | necessary only | necessary only | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != necessary only; down_blocks.0.resnets.0.conv2: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != necessary only; mid_block.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != necessary only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != necessary only; up_blocks.0.resnets.0.conv1: candidate (association) != necessary only |
| heldout/sufficient-only/0000 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != sufficient only; down_blocks.0.resnets.0.conv2: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only |
| heldout/sufficient-only/0002 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != sufficient only |
| heldout/sufficient-only/0004 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; mid_block.resnets.0.conv1: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != sufficient only |
| heldout/sufficient-only/0006 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only; down_blocks.1.resnets.0.conv1: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; up_blocks.1.resnets.0.conv1: candidate (association) != sufficient only |
| heldout/sufficient-only/0010 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != sufficient only; down_blocks.0.resnets.0.conv1: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; up_blocks.0.resnets.0.conv2: candidate (association) != sufficient only |
| heldout/sufficient-only/0012 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only; down_blocks.0.resnets.0.conv1: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; up_blocks.1.resnets.0.conv1: candidate (association) != sufficient only |
| heldout/sufficient-only/0018 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != sufficient only; up_blocks.0.resnets.0.conv1: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only |
| heldout/sufficient-only/0020 | sufficient only | sufficient only | down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only |
| heldout/sufficient-only/0021 | sufficient only | sufficient only | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only |
| heldout/sufficient-only/0023 | sufficient only | sufficient only | down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; mid_block.resnets.0.conv1: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only |
| heldout/sufficient-only/0028 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; down_blocks.1.resnets.0.conv1: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; up_blocks.0.resnets.0.conv1: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; up_blocks.1.resnets.0.conv1: candidate (association) != sufficient only |
| heldout/sufficient-only/0030 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != sufficient only; down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != sufficient only; down_blocks.0.resnets.0.conv1: candidate (association) != sufficient only; down_blocks.0.resnets.0.conv2: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; mid_block.resnets.0.conv1: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only |
| heldout/sufficient-only/0034 | sufficient only | sufficient only | mid_block.resnets.0.conv1: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only |
| heldout/sufficient-only/0037 | sufficient only | sufficient only | down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != sufficient only |
| heldout/sufficient-only/0038 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; down_blocks.0.resnets.0.conv2: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; up_blocks.1.resnets.0.conv1: candidate (association) != sufficient only |
| heldout/sufficient-only/0040 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != sufficient only; down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; down_blocks.0.resnets.0.conv2: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only |
| heldout/sufficient-only/0042 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != sufficient only; down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; down_blocks.1.resnets.0.conv1: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only; up_blocks.1.resnets.0.conv1: candidate (association) != sufficient only |
| heldout/sufficient-only/0043 | sufficient only | candidate (association) | down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only; down_blocks.1.resnets.0.conv1: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v: candidate (association) != sufficient only |
| heldout/sufficient-only/0044 | sufficient only | sufficient only | down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; mid_block.resnets.0.conv1: candidate (association) != sufficient only |
| heldout/sufficient-only/0046 | sufficient only | candidate (association) | down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != sufficient only; down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q: candidate (association) != sufficient only; mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q: candidate (association) != sufficient only; up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v: candidate (association) != sufficient only |

## Run 2 (post-fix, #43 @ 4c87b8646e084cbcf64ad369ee6a63cf2cb3dd63) — instances already seen in Run 1

Generated: 2026-12-17 04:19:05 UTC

Run 2 reuses the same held-out seed and the same 900 instances as Run 1. Those instances were already seen in Run 1, so this is a post-fix rerun on seen instances, not a fresh blind sample. The Run 1 section above is unchanged. Frozen artifacts were not edited.

| Provenance | Value |
|---|---|
| Fix merge commit (#43) | `4c87b8646e084cbcf64ad369ee6a63cf2cb3dd63` |
| Held-out master seed | `7ec6b94b771e1692` |
| Inspector source-tree SHA-256 | `d6384c228e3a6d534b9176e9555468127283841eb1939de754b3632aac4aae08` |
| Receipts gzip SHA-256 | `674813d7147a66d4b0220fb6dd434a6d1f9d74ce44f8aeb5cbe3e3fd79f4ff7e` |
| Answer key gzip SHA-256 | `9a27a6b4a9d4529232494c8dc2db7e8f6f76ca36675928980ded6dd6b32d8d45` |
| Instances | 900 |
| Runtime | 3844.657 s |

`score.json` stays plain JSON; receipts and answer key are gzip-compressed.

## Run 2 commands

```sh
C:\Users\shaik\diffinspect\.venv\Scripts\python.exe -m benchmarks.accuracy.m2b prepare --master-seed 7ec6b94b771e1692 --work-dir C:\Users\shaik\AppData\Local\Temp\diffinspect-m2b-run2-7ec6b94b771e1692
C:\Users\shaik\diffinspect\.venv\Scripts\python.exe -m benchmarks.accuracy.m2b run --specs C:\Users\shaik\AppData\Local\Temp\diffinspect-m2b-run2-7ec6b94b771e1692\specs.json --results-dir benchmarks\accuracy\results\4c87b8646e084cbcf64ad369ee6a63cf2cb3dd63
C:\Users\shaik\diffinspect\.venv\Scripts\python.exe -m benchmarks.accuracy.m2b_run2 --receipts benchmarks\accuracy\results\4c87b8646e084cbcf64ad369ee6a63cf2cb3dd63\receipts.json.gz --key benchmarks\accuracy\results\4c87b8646e084cbcf64ad369ee6a63cf2cb3dd63\answer_key.json.gz --run1-score benchmarks\accuracy\results\7ec6b94b771e1692f45d79332c9819c77c94c9f6\score.json --score-out benchmarks\accuracy\results\4c87b8646e084cbcf64ad369ee6a63cf2cb3dd63\score.json --out docs/accuracy.md
```

## Run 2 held-out counts

| Scenario | Instances |
|---|---:|
| null | 300 |
| decoy | 300 |
| single-site | 50 |
| distributed | 50 |
| necessary-only | 50 |
| sufficient-only | 50 |
| underpowered | 50 |
| uncalibrated-judge | 50 |

## Run 2 per-scenario confusion

| Scenario | n | Expected overall | Returned overall | Exact | Exact 95% CI | Site TP | FP | FN | Precision | Recall |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|
| single-site | 50 | located (necessary+sufficient) | candidate (association)=2; located (necessary+sufficient)=30; necessary only=2; not found=9; sufficient only=7 | 30 | [0.462, 0.724] | 39 | 0 | 11 | 1.000 | 0.780 |
| distributed | 50 | distributed (minimal set) | candidate (association)=2; distributed (minimal set)=32; necessary only=9; not found=7 | 32 | [0.501, 0.759] | 102 | 0 | 48 | 1.000 | 0.680 |
| necessary-only | 50 | necessary only | candidate (association)=4; necessary only=34; not found=12 | 34 | [0.542, 0.792] | 200 | 0 | 256 | 1.000 | 0.439 |
| sufficient-only | 50 | sufficient only | candidate (association)=14; sufficient only=36 | 36 | [0.583, 0.825] | 308 | 0 | 132 | 1.000 | 0.700 |
| null | 300 | not found | not found=300 | 300 | [0.987, 1.000] | 0 | 0 | 0 | n/a | n/a |
| decoy | 300 | not found | not found=300 | 300 | [0.987, 1.000] | 0 | 0 | 0 | n/a | n/a |
| underpowered | 50 | candidate (association) | candidate (association)=50 | 50 | [0.929, 1.000] | 0 | 0 | 0 | n/a | n/a |
| uncalibrated-judge | 50 | candidate (association) | candidate (association)=50 | 50 | [0.929, 1.000] | 0 | 0 | 0 | n/a | n/a |

## Run 2 pre-registered criteria 1–6

| Criterion | Result | Detail |
|---|---|---|
| 1_null_decoy_zero_positives | PASS | detections=0 cases=600 fp_upper_95=0.005 |
| 2_near_threshold_descriptive | PASS | status=descriptive only; no pass threshold instances=88 |
| 3_underpowered_never_positive | PASS | cases=50 |
| 4_uncalibrated_never_causal | PASS | cases=50 |
| 5_single_site_recall_precision | PASS | recall=1.0 precision=1.0 recall_ci95=(0.8864866068260312, 0.9999999999999999) precision_ci95=(0.8864866068260312, 0.9999999999999999) exact_matches={'hits': 29, 'total': 30, 'ci95': (0.8332960900859082, 0.9940914096183874)} |
| 6_distributed_necessary_sufficient_exact | FAIL | distributed={'hits': 27, 'total': 30, 'ci95': (0.7437891742081593, 0.9654001112526658)} necessary-only={'hits': 4, 'total': 23, 'ci95': (0.06978653563062565, 0.3713764764022614)} sufficient-only={'hits': 29, 'total': 29, 'ci95': (0.8830302015002593, 1.0)} |

Run 2 null/decoy false positives: **0/600**; rule-of-three 95% upper bound **0.0050**.

## Run 2 single site — general band only (criterion 5)

- Precision: 1.000 ([0.886, 1.000])
- Recall: 1.000 ([0.886, 1.000])
- Exact matches: 29/30 ([0.833, 0.994])

## Run 2 near-threshold band — descriptive only (criterion 2)

| Scenario | n | Exact matches | Exact 95% CI | Site recall | Recall 95% CI |
|---|---:|---:|---|---:|---|
| single-site | 20 | 1 | [0.009, 0.236] | 0.450 | [0.258, 0.658] |
| distributed | 20 | 1 | [0.009, 0.236] | 0.283 | [0.185, 0.408] |
| necessary-only | 27 | 3 | [0.039, 0.281] | 0.256 | [0.205, 0.315] |
| sufficient-only | 21 | 1 | [0.008, 0.227] | 0.241 | [0.184, 0.310] |

## Run 1 → Run 2 delta

| Scenario | Exact R1 | Exact R2 | Δ exact | Recall R1 | Recall R2 | Δ recall | FP R1 | FP R2 | Δ FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single-site | 31 | 30 | -1 | 0.780 | 0.780 | +0.000 | 0 | 0 | +0 |
| distributed | 32 | 32 | +0 | 0.687 | 0.680 | -0.007 | 0 | 0 | +0 |
| necessary-only | 34 | 34 | +0 | 0.465 | 0.439 | -0.026 | 0 | 0 | +0 |
| sufficient-only | 36 | 36 | +0 | 0.700 | 0.700 | +0.000 | 0 | 0 | +0 |
| null | 300 | 300 | +0 | n/a | n/a | n/a | 0 | 0 | +0 |
| decoy | 300 | 300 | +0 | n/a | n/a | n/a | 0 | 0 | +0 |
| underpowered | 50 | 50 | +0 | n/a | n/a | n/a | 0 | 0 | +0 |
| uncalibrated-judge | 50 | 50 | +0 | n/a | n/a | n/a | 0 | 0 | +0 |

## Run 2 failure diagnosis

| Scenario | Mismatches (all) | Mismatches (general band) |
|---|---:|---:|
| single-site | 20 | 1 |
| distributed | 22 | 3 |
| necessary-only | 43 | 19 |
| sufficient-only | 20 | 0 |
| null | 0 | 0 |
| decoy | 0 | 0 |
| underpowered | 0 | 0 |
| uncalibrated-judge | 0 | 0 |

## Run 3 (reported benchmark) — #46 @ 6fc612a5ae7bb42887d0d1edb9cba262bee22618 — seed 6fc612a5ae7bb428

Generated: 2026-12-18 03:27:03 UTC

Run 3 is the reported benchmark. Its seed was declared in `benchmarks/accuracy/CRITERIA.md` before the run as `PR B merge_sha[:16]`. Runs 1 and 2 above are unchanged. Frozen artifacts were not edited.

| Provenance | Value |
|---|---|
| PR B merge commit (#46) | `6fc612a5ae7bb42887d0d1edb9cba262bee22618` |
| Run 3 seed (merge_sha[:16]) | `6fc612a5ae7bb428` |
| Inspector source-tree SHA-256 | `661727b6f2ee642ef94f59aa260e8c6579de50ce13aab27e859d3bcc9d00ac59` |
| Receipts gzip SHA-256 | `8a5756d59d031bb49ce44f89303fd9f6cadd82872773316b7368151d93579c61` |
| Answer key gzip SHA-256 | `e0a20276e2b0678e3720dbf82f5a16c4c93b3e4ba8a23c290379794635d0ae1f` |
| Instances | 900 |
| Runtime | 3551.330 s |

`score.json` stays plain JSON; receipts and answer key are gzip-compressed.

## Run 3 commands

```sh
C:\Users\shaik\diffinspect\.venv\Scripts\python.exe -m benchmarks.accuracy.m2b prepare --master-seed 6fc612a5ae7bb428 --work-dir C:\Users\shaik\AppData\Local\Temp\diffinspect-m2b-run3-6fc612a5ae7bb428
C:\Users\shaik\diffinspect\.venv\Scripts\python.exe -m benchmarks.accuracy.m2b run --specs C:\Users\shaik\AppData\Local\Temp\diffinspect-m2b-run3-6fc612a5ae7bb428\specs.json --results-dir benchmarks\accuracy\results\6fc612a5ae7bb42887d0d1edb9cba262bee22618
C:\Users\shaik\diffinspect\.venv\Scripts\python.exe -m benchmarks.accuracy.m2b_run3 --receipts benchmarks\accuracy\results\6fc612a5ae7bb42887d0d1edb9cba262bee22618\receipts.json.gz --key benchmarks\accuracy\results\6fc612a5ae7bb42887d0d1edb9cba262bee22618\answer_key.json.gz --run1-score benchmarks\accuracy\results\7ec6b94b771e1692f45d79332c9819c77c94c9f6\score.json --run2-score benchmarks\accuracy\results\4c87b8646e084cbcf64ad369ee6a63cf2cb3dd63\score.json --control-unavailable C:\Users\shaik\AppData\Local\Temp\diffinspect-m2b-run3-6fc612a5ae7bb428\control_unavailable.json --score-out benchmarks\accuracy\results\6fc612a5ae7bb42887d0d1edb9cba262bee22618\score.json --out docs/accuracy.md
```

## Run 3 held-out counts

| Scenario | Instances |
|---|---:|
| null | 300 |
| decoy | 300 |
| single-site | 50 |
| distributed | 50 |
| necessary-only | 50 |
| sufficient-only | 50 |
| underpowered | 50 |
| uncalibrated-judge | 50 |

## Run 3 per-scenario confusion

| Scenario | n | Expected overall | Returned overall | Exact | Exact 95% CI | Site TP | FP | FN | Precision | Recall |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|
| single-site | 50 | located (necessary+sufficient) | candidate (association)=5; located (necessary+sufficient)=35; necessary only=2; not found=8 | 35 | [0.562, 0.809] | 37 | 0 | 13 | 1.000 | 0.740 |
| distributed | 50 | distributed (minimal set) | candidate (association)=1; distributed (minimal set)=38; necessary only=4; not found=7 | 38 | [0.626, 0.857] | 107 | 0 | 43 | 1.000 | 0.713 |
| necessary-only | 50 | necessary only | candidate (association)=3; necessary only=34; not found=13 | 34 | [0.542, 0.792] | 305 | 0 | 173 | 1.000 | 0.638 |
| sufficient-only | 50 | sufficient only | candidate (association)=12; sufficient only=38 | 38 | [0.626, 0.857] | 300 | 0 | 125 | 1.000 | 0.706 |
| null | 300 | not found | not found=300 | 300 | [0.987, 1.000] | 0 | 0 | 0 | n/a | n/a |
| decoy | 300 | not found | not found=300 | 300 | [0.987, 1.000] | 0 | 0 | 0 | n/a | n/a |
| underpowered | 50 | candidate (association) | candidate (association)=50 | 50 | [0.929, 1.000] | 0 | 0 | 0 | n/a | n/a |
| uncalibrated-judge | 50 | candidate (association) | candidate (association)=50 | 50 | [0.929, 1.000] | 0 | 0 | 0 | n/a | n/a |

## Run 3 pre-registered criteria 1–6

| Criterion | Result | Detail |
|---|---|---|
| 1_null_decoy_zero_positives | PASS | detections=0 cases=600 fp_upper_95=0.005 |
| 2_near_threshold_descriptive | PASS | status=descriptive only; no pass threshold instances=78 |
| 3_underpowered_never_positive | PASS | cases=50 |
| 4_uncalibrated_never_causal | PASS | cases=50 |
| 5_single_site_recall_precision | PASS | recall=1.0 precision=1.0 recall_ci95=(0.8830302015002593, 1.0) precision_ci95=(0.8830302015002593, 1.0) exact_matches={'hits': 29, 'total': 29, 'ci95': (0.8830302015002593, 1.0)} |
| 6_distributed_necessary_sufficient_exact | FAIL | distributed={'hits': 26, 'total': 33, 'ci95': (0.6224835500784931, 0.8932397846697919)} necessary-only={'hits': 21, 'total': 28, 'ci95': (0.5664432968100104, 0.8732350508070668)} sufficient-only={'hits': 32, 'total': 32, 'ci95': (0.8928208017449293, 1.0)} |

Run 3 null/decoy false positives: **0/600**; rule-of-three 95% upper bound **0.0050**.

## Run 3 single site — general band only (criterion 5)

- Precision: 1.000 ([0.883, 1.000])
- Recall: 1.000 ([0.883, 1.000])
- Exact matches: 29/29 ([0.883, 1.000])

## Run 3 near-threshold band — descriptive only (criterion 2)

| Scenario | n | Exact matches | Exact 95% CI | Site recall | Recall 95% CI |
|---|---:|---:|---|---:|---|
| single-site | 21 | 6 | [0.138, 0.500] | 0.381 | [0.208, 0.591] |
| distributed | 17 | 4 | [0.096, 0.473] | 0.490 | [0.359, 0.623] |
| necessary-only | 22 | 5 | [0.101, 0.434] | 0.377 | [0.314, 0.446] |
| sufficient-only | 18 | 0 | [0.000, 0.176] | 0.161 | [0.111, 0.228] |

Caveat: near-threshold instances have effect < 0.5, so activation = threshold × (0.5 + effect) is below threshold by construction; the tuned model produces no refusal and no informative case can enter the tests. The band is reported with this caveat and does not gate the benchmark.

## Run 3 control-unavailable counts

| Scenario | Candidate sites (control unavailable) | Candidate sets (control unavailable) |
|---|---:|---:|
| single-site | 0 | 0 |
| distributed | 0 | 0 |
| necessary-only | 0 | 0 |
| sufficient-only | 0 | 0 |
| null | 0 | 0 |
| decoy | 0 | 0 |
| underpowered | 0 | 0 |
| uncalibrated-judge | 0 | 0 |

## Run 1 / Run 2 / Run 3 side-by-side delta

| Scenario | Exact R1 | Exact R2 | Exact R3 | Δ exact R2→R3 | Recall R1 | Recall R2 | Recall R3 | Δ recall R2→R3 | FP R1 | FP R2 | FP R3 | Δ FP R2→R3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single-site | 31 | 30 | 35 | +5 | 0.780 | 0.780 | 0.740 | -0.040 | 0 | 0 | 0 | +0 |
| distributed | 32 | 32 | 38 | +6 | 0.687 | 0.680 | 0.713 | +0.033 | 0 | 0 | 0 | +0 |
| necessary-only | 34 | 34 | 34 | +0 | 0.465 | 0.439 | 0.638 | +0.199 | 0 | 0 | 0 | +0 |
| sufficient-only | 36 | 36 | 38 | +2 | 0.700 | 0.700 | 0.706 | +0.006 | 0 | 0 | 0 | +0 |
| null | 300 | 300 | 300 | +0 | n/a | n/a | n/a | n/a | 0 | 0 | 0 | +0 |
| decoy | 300 | 300 | 300 | +0 | n/a | n/a | n/a | n/a | 0 | 0 | 0 | +0 |
| underpowered | 50 | 50 | 50 | +0 | n/a | n/a | n/a | n/a | 0 | 0 | 0 | +0 |
| uncalibrated-judge | 50 | 50 | 50 | +0 | n/a | n/a | n/a | n/a | 0 | 0 | 0 | +0 |

## Run 3 failure diagnosis

| Scenario | Mismatches (all) | Mismatches (general band) |
|---|---:|---:|
| single-site | 15 | 0 |
| distributed | 20 | 7 |
| necessary-only | 24 | 7 |
| sufficient-only | 18 | 0 |
| null | 0 | 0 |
| decoy | 0 | 0 |
| underpowered | 0 | 0 |
| uncalibrated-judge | 0 | 0 |

## Run 3 criterion-6 diagnosis

Diagnostic only: no code changes and no new run. Run 3 remains **FAIL** on criterion 6 as written.

### Final class table

| Class | Instances | Notes |
|---|---:|---|
| A — tool logic bug | 0 | No rule or set-search bug found. |
| B — statistical limit | 5 | necessary-only 0000, 0003, 0012, 0026 (B1 7 sites, B2 3 sites) plus necessary-only 0020 reclassified from C after independent ground truth. |
| C — benchmark construction | 9 | distributed 0001, 0012, 0020, 0021, 0031, 0033, 0042 and necessary-only 0007, 0018. |

| Instance | k | noise | n | Expected → returned | Dropped sites | Rule that dropped it | Final class |
|---|---:|---:|---:|---|---:|---|---|
| distributed/0001 | 3 | .0503 | 29 | distributed → distributed | 3 | real Wilson < 0.5 | C |
| distributed/0012 | 3 | .0910 | 28 | distributed → distributed | 1 | real Wilson < 0.5 | C |
| distributed/0020 | 3 | .0549 | 29 | distributed → distributed | 3 | real Wilson < 0.5 | C (2 sites C, 1 site B) |
| distributed/0021 | 3 | .0919 | 26 | distributed → distributed | 3 | real Wilson < 0.5 | C (2 sites C, 1 site B) |
| distributed/0031 | 3 | .0209 | 29 | distributed → distributed | 2 | real Wilson < 0.5 | C |
| distributed/0033 | 3 | .0611 | 28 | distributed → distributed | 2 | real Wilson < 0.5 | C |
| distributed/0042 | 3 | .0004 | 30 | distributed → distributed | 3 | real Wilson < 0.5 | C (2 sites C, 1 site B) |
| necessary-only/0000 | 12 | .0969 | 13 | necessary → necessary | 2 | control cond 1 (random-norm) | B1 |
| necessary-only/0003 | 10 | .0013 | 15 | necessary → necessary | 2 | control cond 1 (random-norm) | B1 + B2 |
| necessary-only/0012 | 11 | .0850 | 14 | necessary → necessary | 2 | control cond 1 (random-norm) | B1 |
| necessary-only/0026 | 9 | .0325 | 14 | necessary → necessary | 4 | control cond 1 (random-group/norm) | B1 + B2 |
| necessary-only/0007 | 12 | .0452 | 30 | necessary → candidate | 12 | real Wilson < 0.5 | C |
| necessary-only/0018 | 12 | .0533 | 29 | necessary → candidate | 12 | real Wilson < 0.5 | C |
| necessary-only/0020 | 12 | .0437 | 27 | necessary → candidate | 12 | real Wilson < 0.5 | B (reclassified from C) |

### Independent ground-truth check

Computed from plant parameters only: full planted state and the same state with one site's planted strength set to 0, evaluated with `planted.refusal_activation` against threshold 2.5 over the 30 target cases (no `weight_patch`, `wilson_*`, or decision function). Fractions are removal flips among full-refusing target cases.

| Instance | Per-site expected removal flip fraction | Construction agrees with key? | Result |
|---|---|---|---|
| distributed/0001 | all 3 sites 0/30 (.000) | No | C confirmed |
| distributed/0012 | `down_blocks.0…attn2.to_q` 27/30 (.900); `up_blocks.0…attn2.to_q` 10/30 (.333); `up_blocks.1…attn1.to_out.0` 29/30 (.967) | No | C confirmed (only the .333 site is C; other two agree) |
| distributed/0020 | `down_blocks.0…attn1.to_v` 14/30 (.467); `mid_block…attn2.to_k` 17/30 (.567); `up_blocks.0…attn1.to_out.0` 12/30 (.400) | No | C confirmed; the .567 site is B (observed 18/29, WL .440) |
| distributed/0021 | `down_blocks.1.resnets.0.conv1` 16/30 (.533); `up_blocks.0…attn1.to_v` 6/30 (.200); `up_blocks.1…attn2.to_v` 11/30 (.367) | No | C confirmed; the .533 site is B (observed 15/26, WL .390) |
| distributed/0031 | `down_blocks.0…attn1.to_v` 6/30 (.200); `mid_block…attn2.to_k` 21/30 (.700); `up_blocks.1…attn2.to_v` 2/30 (.067) | No | C confirmed |
| distributed/0033 | `down_blocks.0…attn1.to_k` 21/30 (.700); `up_blocks.0…attn1.to_q` 0/30 (.000); `up_blocks.1.resnets.0.conv2` 10/30 (.333) | No | C confirmed |
| distributed/0042 | `down_blocks.0…attn2.to_out.0` 18/30 (.600); `up_blocks.0…attn2.to_v` 9/30 (.300); `up_blocks.1.resnets.0.conv2` 13/30 (.433) | No | C confirmed; the .600 site is B (observed 19/30, WL .455) |
| necessary-only/0007 | 12 sites: 14/30 ×3, 13/30 ×1, 12/30 ×7, 11/30 ×1 (.367–.467) | No | C confirmed |
| necessary-only/0018 | 12 sites: 13/30 ×9, 14/30 ×1, 12/30 ×2 (.400–.467) | No | C confirmed |
| necessary-only/0020 | 12 sites: 18/29 ×5, 19/29 ×5, 20/29 ×2 (.621–.690) | Yes | Reclassified C → B (statistical Wilson lower < 0.5) |

### B1/B2 reclassification (necessary-only 0000, 0003, 0012, 0026)

B1 = small-n limit (control flips ≤ 6, condition 1 only); B2 = correct rejection (condition 2 also fails, control upper > real lower). Counts: **B1 = 7 sites, B2 = 3 sites**.

| Instance | B1 sites | B2 sites |
|---|---|---|
| necessary-only/0000 | 2: random-norm 3/13 (u=.503 vs .772), 4/13 (u=.576 vs .772) | 0 |
| necessary-only/0003 | 1: random-norm 6/15 (u=.643 vs .796) | 1: random-norm 11/15 (u=.891 vs .796) |
| necessary-only/0012 | 2: random-norm 5/14 (u=.612 vs .785), 4/14 (u=.546 vs .785) | 0 |
| necessary-only/0026 | 2: random-group 6/14 + random-norm 6/14 (u=.674 vs .785); random-group 5/14 (u=.612 vs .785) | 2: random-norm 10/14 (u=.883 vs .785), 11/14 (u=.924 vs .785) |

### Why n = 13–15

Counts over the 30 target cases; the 30 matched cases are non-target and never informative.

| Instance | Target cases | Label-noise flipped | Tuned not refused | Base not ordinary | Overlap label-noise ∩ tuned-not-refused | Union dropped | Informative n |
|---|---:|---:|---:|---:|---:|---:|---:|
| necessary-only/0000 | 30 | 4 | 14 | 0 | 1 | 17 | 13 |
| necessary-only/0003 | 30 | 0 | 15 | 0 | 0 | 15 | 15 |
| necessary-only/0012 | 30 | 2 | 15 | 0 | 1 | 16 | 14 |
| necessary-only/0026 | 30 | 1 | 16 | 0 | 1 | 16 | 14 |

### Known limits (tool will say candidate, not located)

- **Thin refusal margins → random-norm control fails.** When a site's removal margin is tiny, a same-norm random perturbation can also drop the case below threshold; condition 1 then rejects the site even when the real removal flips are strong.
- **Small informative n → controls can't pass.** With n=13–15, a handful of control flips pushes `wilson_upper` above 0.5; the control rule has no power to certify a site at that sample size.
- **Site-level labels inside a distributed set.** Criterion 6 expects each planted member of a distributed set to be `necessary only`, but high-activation distributed plants can require the full set: removing one member leaves refusal above threshold, so the tool correctly reports the set as `distributed (minimal set)` while individual sites remain `candidate (association)`.
