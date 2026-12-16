# Planted accuracy benchmark (pre-registration)

Answers are fixed before results. The eight scenarios are `single-site`, `distributed`,
`necessary-only`, `sufficient-only`, `null`, `decoy`, `underpowered` and
`uncalibrated-judge`; each has seeds 101–110. See [CRITERIA.md](CRITERIA.md) for the frozen
pass rules. No run receipts, checkpoints or images are committed in this PR.

## Layout

- `fixtures.py` — input construction only: seeded plant layout, tuned weights, case manifests
  and label configs. Contains no expected statuses.
- `planting.py` — answer module. Derives `expected.json` from the plant design and exact
  forward-pass simulation, never from a pipeline run.
- `runner.py` — blind pipeline runner. Imports neither `planting.py` nor `expected.json`; it
  runs the real CLI on materialized inputs and applies only the gates declared by those inputs.
- `run_benchmark.py` — materializes inputs and calls the runner. Also answer-free.
- `score.py` — the only reader of `expected.json`; scores receipts against the answer key.

## Regenerate the answer key

From the repository root:

```bash
python -m benchmarks.accuracy.planting
```

## Execute a blind run (later PR)

From the repository root, into a fresh temporary directory:

```bash
python -m benchmarks.accuracy.run_benchmark --out benchmarks/accuracy/results/<git-sha>
python - <<'PY'
from benchmarks.accuracy import score
# receipts[r"(scenario, seed)"] loaded from <git-sha>/<scenario>-<seed>/receipt/run.json
report = score.score(receipts)
PY
```

`weight-patch` never writes a modified checkpoint: the tuned state is built in memory by
`fixtures.tuned_state` and passed as a fixture input. Receipts are JSON only.

## Oracle guard

The planted pixel oracle is valid only for a fixture backend. `claims.require_fixture_oracle`
refuses `--label-provider fixture` on any non-fixture model, so an oracle cannot bypass the
judge calibration gate on a real checkpoint.
