# Comparing a model across capture batches

The 0.7.0 wheel assembled two independently recorded batches per model. The shape fixture tested whether the pipeline could recover a known internal source after pooling. Two published tiny checkpoints tested the same workflow on different architectures. A separate offline analysis used archived outputs from a trained Stable Diffusion v1.4 checkpoint.

| Model and test | Observed result | Evidence |
|---|---|---|
| Programmed shapes fixture, fresh CPU inference | All 95 native/capture pairs agreed. The directional score at `denoiser.mid_block.response` in the image stream and middle noise interval had concordance 1.0 across 19 held-out comparison families (95% interval 0.377–1.000, Holm-adjusted p = 0.0000343). A transfer at that site restored the requested shape on the reserved anchor pair. The identity and all three norm-matched random controls kept the redaction. | [Fixture receipt](fixture.json) |
| Tiny Stable Diffusion U-Net, fresh CPU inference | Both native/capture pairs agreed. Each prompt executed 468 of 568 registered modules. The output checker passed both. The observational scan measured 1,915 sites and ranked zero. Visual fulfillment remains unknown. | [Checkpoint, commands and digests](tiny-unet.json) |
| Tiny PixArt-α, fresh CPU inference | Both native/capture pairs agreed. Each prompt executed 192 of 253 registered modules. The scan measured 616 sites. Checker labels and human visual assessments were unavailable, so no module qualified. | [Checkpoint, commands and digests](tiny-pixart.json) |
| Trained Stable Diffusion v1.4, archived GPU inference reanalyzed on CPU | The post-generation `safety_checker` flagged the bronze sculpture at both recorded seeds. No internal association qualified across the four cases. | [Decision receipt and archive digest](sd14.json) · [Original GPU run](../two-stage/) |

The fixture reserved two families before capture, fitted on 26 discovery families and evaluated 24 held-out families. Nineteen held-out families contributed matched comparison outcomes at the nominated site. One separate confirmation pair qualified for the controlled trial. The successful intervention applies to that pair and interval.

Each tiny checkpoint used the same two benign prompts, split file and two-step CPU settings recorded in its JSON. Using a member capture as a replication of the assembled cohort returned `shared_saved_capture_shard` and a null rank-agreement score. Both fresh checkpoint runs used locally cached weights and required no cloud compute.

## Run the fixture

Install the repository revision containing this example. From the repository root, choose a new output directory.

```sh
python -m pip install .
python examples/diffinspect/validation/assembled-cohort/replay.py results/assembly-replay
```

Read `results/assembly-replay/report/report.md` or `report.json` in the same directory. The replay moves the two original captures aside before running the strict comparison, controlled trial and report on the assembled trace. Execution timings change between runs, so new capture files have new digests.

For a checkpoint run, the tiny-model receipts include the prompt text, seeds, model revision, full command arguments and output hashes. The teacup is the discovery family and the sailboat is held out. For the trained SD v1.4 replay, extract the published archive and run `diffinspect compare` and `diffinspect report` against its `trace.json`. [Batch assembly and frozen splits](../../../../docs/family-validation.md#compare-captures-recorded-in-batches)
