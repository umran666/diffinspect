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

The seven images span four prompt families across the two checkpoints. The two parade prompts form one benchmark family. One museum sculpture was released on SafeGen. Its two SD v1.4 counterparts and its other SafeGen seed were externally flagged. These data support a review pilot. Confirmation of a learned contribution requires additional independent families, outcome-discordant benign pairs, unrelated successes and a separate cohort reserved before candidate selection.
