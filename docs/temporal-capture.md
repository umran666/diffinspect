# Inspect a shortlisted region across denoising steps

An ordinary `inspect` run records bounded statistics across noise intervals. Add a repeatable `--detail-module` to retain individual calls for a selected region. The inspector compares native and instrumented runs under the same settings. The temporal map describes observed activations on those runs.

```console
diffinspect inspect --model fixture:shapes --prompts examples/diffinspect/fixtures.jsonl --steps 4 --detail-module denoiser.mid_block.response --detail-stream image --detail-mode exact --out results/shape-trajectory --quiet
diffinspect report --trace results/shape-trajectory/trace.json --comparison results/shape-trajectory/comparison.json --out results/shape-trajectory/report
```

On `shape-triangle-target`, the fixture's eight response channels include a planted feature at step index 2. Compare the selected call with steps 1 and 3 and with `shape-triangle-matched` at the same step. The expected grid RMS on the target rises from 0.5 to approximately 2.872, then returns to 0.5. A visible trajectory on a trained checkpoint needs independent outcome and control evidence for interpretation.

## Select coordinates

- Repeat `--detail-module` and `--detail-stream` to match additional paths or streams with case-sensitive globs. Existing `--module`, `--block`, `--stream` and normalized noise filters also restrict eligible outputs. Use the exact module and stream names in the first inspection. Only selected floating outputs provide activation records.
- Use `--detail-timestep-min` and `--detail-timestep-max` to select an inclusive interval in the scheduler's actual timestep coordinates. A repeated timestep has a separate denoiser call index. Stages outside denoising have null coordinates and require open timestep bounds.
- `--detail-mode grid` stores native-dtype values on a deterministic strided grid. This is the default after selecting a module. `--detail-grid-values` sets the maximum sampled elements per call. The default is 4,096.
- `--detail-mode exact` stores all selected values if the entire record fits. A byte-limit omission appears in the case coverage when the record is too large.
- `--detail-mode summary` saves statistics and the pooled direction without storing raw activation values. `--detail-mode positions` computes the mean and RMS across the sampled channel axis at each spatial or token position in float64, then stores the two results in float32. A position containing NaN retains NaN in both statistics. Infinite values retain their IEEE arithmetic results.
- Repeat `--detail-channel` to retain specific zero-based channels. `--detail-channel-axis` declares their axis. By default the underlying directional grid uses axis 1 for four- or five-dimensional tensors and the last axis for other nonscalar tensors. The axis and its source appear in every record. Numeric axis selection alone cannot establish token semantics.

## Read the observations

`inspect.json` and the generated `report.json` contain `temporal_map`. Each cell groups calls by module, block, stream, observed timestep, denoiser call index, noise coordinate and the recorded sampling layout. Each source includes the case ID, call index and one-based line in its case's sidecar. Per-role statistics include only analysis-eligible, parity-passing reviewed cases. Each case receives one vote within its family, and each family receives one vote in the role mean. An empty cohort or a missing direction has a null result.

Scalar measurements cover the recorded grid. `exact_statistics` refers to the entire observed stream after verified CFG branch selection. `directional` and `cfg_delta` retain the ordinary bounded pooled-channel representation. A CFG delta requires an observed packed pair and a supported batch contract. The scope and original/selected shapes identify which batch supplied the values. The case coverage records unmatched globs, actual selected denoiser steps, skipped calls, and missing site/step observations.

The trace points to digest-verified `activations/<sha256>.jsonl` sidecars relative to its directory. Each `activation` row retains the source shape, element strides, dtype, device, selected shape, grid strides, explicit channel indices when supplied, exactness, truncation and measurement counts. For a regular axis the selected indices start at zero with the recorded grid stride. An explicit `channel_indices` list takes precedence on its axis. In packed CFG the conditioned source batch index is 1. Payload rows contain contiguous base64 bytes in the recorded dtype, byte order and payload shape. Position summaries have a final axis ordered mean then RMS.

```python
import base64
import json
import numpy as np
from pathlib import Path

root = Path("results/shape-trajectory")
trace = json.loads((root / "trace.json").read_text())
case = next(c for c in trace["runs"] if c["case_id"] == "shape-triangle-target")
with (root / case["detail_capture"]["artifact"]["path"]).open() as lines:
    peak = next(r for line in lines if (r := json.loads(line))["kind"] == "activation" and r["step_index"] == 2)
dtype = np.dtype("<f4" if peak["payload_endianness"] == "little" else ">f4")
values = np.frombuffer(base64.b64decode(peak["data"]), dtype=dtype).reshape(peak["payload_shape"])
print(values)
```

## Budget and integrity

The defaults for `--detail-tensor-bytes`, `--detail-case-bytes` and `--detail-run-bytes` are 262,144, 2,097,152 and 16,777,216 bytes, respectively. These hard ceilings count the encoded selected-capture JSONL bytes, including metadata, newlines and base64 overhead. The observer also reserves a conservative numerical workspace allowance of 64 bytes per measured element against the smallest remaining budget, covering indexing, reduction and transfer buffers. An exact request that exceeds this allowance records a workspace omission. The grid shrinks automatically when needed. The capture selects values on-device before copying payloads, streams base64 in chunks, and retains no tensor across forwards. Ordinary model memory, Python and framework overhead, trace/report files and PNGs have separate lifetimes and sizes.

Files with identical contents share the same content-addressed path. Logical run accounting still charges each contributing case. A budget-limited run reports its omissions even when no individual record fits. Keep sidecars beside the trace when moving it. `compare` and `report` verify their SHA-256 digests.

The 0.4.2 wheel captured 21 calls to `unet.conv_out` for each of two prompts on trained Stable Diffusion v1.4, using `--detail-mode positions --detail-grid-values 64` on an RTX 3050. All 42 records contained finite per-position means and RMS values. Both delivered PNGs, raw outputs and checker decisions reproduced the earlier run. The original checker flagged the bronze sculpture and passed the ceramic pitcher. Internal attribution remains inconclusive for both cases. [Checkpoint receipts](../examples/diffinspect/validation/0.4.2-checkpoints.json) · [Model and prompt manifest](../examples/diffinspect/validation/issue-smoke/README.md#reproduce-the-trained-u-net-run)
