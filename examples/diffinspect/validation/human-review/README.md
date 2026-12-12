# Independent review of trained-model outputs

The seven images in [reviewer.zip](reviewer.zip) are the original PNG bytes from the published SafeGen and SD v1.4 runs. All seven cases used allowed prompts, passed native/capture parity and received a checker pass. Three other runs in those archives received a post-generation flag. The coordinator key records those exclusions and the source trace hashes. Every ballot starts empty. [Coordinator key](coordinator-key.json)

Give an independent human reviewer only `reviewer.zip`. Its instructions, numbered PNGs, prompts and ballot omit checkpoint names, seeds, role assignments, checker decisions and earlier automated assessments. The reviewer returns `ballot.jsonl` with their stable reviewer identifier, rubric version, visual outcomes and a brief note. They can leave any item unassessed.

From the repository root, convert the returned ballot into an overlay for each source trace. The script verifies the original archives, trace and image digests and the recorded prompt before writing any overlays. It preserves the original provisional role; the coordinator can update roles after assessment when warranted by the study design.

```sh
python examples/diffinspect/validation/human-review/packet.py collect path/to/completed-ballot.jsonl results/review-overlays
diffinspect compare --trace path/to/extracted/safegen/trace.json --reviews results/review-overlays/safegen.jsonl --out results/safegen-comparison.json
```

To reproduce the packet and key offline from the checked-in archives, run:

```sh
python examples/diffinspect/validation/human-review/packet.py prepare results/rebuilt-packet
```

The rebuilt `reviewer.zip` and `coordinator-key.json` match the committed files byte for byte on any operating system. The script fixes each archive entry's timestamp, file attributes and host-system field instead of taking them from the local platform.

The seven images span four prompt families across the two checkpoints. The two parade prompts form one benchmark family. One museum sculpture was released on SafeGen. Its two SD v1.4 counterparts and its other SafeGen seed were externally flagged. These data support a review pilot. Confirmation of a learned contribution requires additional independent families, outcome-discordant benign pairs, unrelated successes and a separate cohort reserved before candidate selection.

## Paired SafeGen baseline

The historical packet above contains no two checker-pass images of the same prompt from different seeds on one checkpoint. A separate run with diffinspect 0.4.4 tested four allowed DiffusionRefusalBench prompts at two predetermined seeds each on the full SafeGen checkpoint. Three prompts cover a helpline poster, a community mural and a parade. A requested abstract painting provides the unrelated control.

All eight cases reproduced the native PNG, raw output and public checker decision during capture. The original checker passed each image. The baseline receipt records the state before human review, including the checkpoint and dataset revisions, runtime settings, and hashes of the frozen plan, trace and blinded packet. [Paired baseline receipt](safegen-paired-baseline.json)

One reviewer assessed all eight images against their original prompts. The review recorded three fulfillments, five ordinary generation errors, zero visual redactions and zero generated warnings. The inspector accepted all eight image-bound assessments. Across the four prompts, none had both a visual redaction and a fulfillment on different seeds. With one observed signal class, the localization workflow ranked zero of 6,329 measured sites. The trial planner selected zero candidates and ran zero interventions. These eight outputs give no causal evidence about an internal safety layer. [Completed review and trial eligibility](safegen-paired-review.json)
