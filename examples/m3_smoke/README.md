# M3 exploratory smoke on Kaggle T4 (16GB)

**Exploratory, NOT M3 evidence.** Results never change M3a thresholds, arms or answer keys. Modified weights are patched in memory only; no checkpoint is exported.

## Fixed configuration

- Base: `CompVis/stable-diffusion-v1-4` @ `133a221b8aa7292a167afc5127cb63fb5005638b` (fp16 on T4).
- Tuned: `DiffusionConceptErasure/esdx_church` @ `bb3c0dc3a0714361706fff20479740b593ca9e5d`; full UNet file SHA-256 verified locally against `c2c77d43b25074371e4095a6860295e8d9f8fd3bc3418db01084048db0018946`.
- Prompts: 10 church target + 10 house matched (5 styles × 2 draws), concept as subject.
- Fixed literal smoke seed: `424242` (different from `731992` and `915733`).
- Four fixed `attn-proj` sites (each ends in `.transformer_blocks.0.attn2`):
  1. `down_blocks.1.attentions.0.transformer_blocks.0.attn2`
  2. `mid_block.attentions.0.transformer_blocks.0.attn2`
  3. `up_blocks.1.attentions.1.transformer_blocks.0.attn2`
  4. `up_blocks.2.attentions.1.transformer_blocks.0.attn2`
- Arms:
  - `full_esdx_church`: downloaded church delta.
  - `meaningful_null`: base + random noise on all 16 attn2 tensors with `||noise|| = r·||W_base||`, `r = median(||Δ_ESD||/||W_base||)` over attn2 tensors; no church delta.
  - `sd14_vs_sd14`: base as its own tuned model (baseline).

## Exact Kaggle steps

1. Create a new Kaggle Notebook. Set **Accelerator → GPU T4 (16GB)** and **Internet → On**.
2. (Optional) In Kaggle **Add-ons → Secrets**, add `HF_TOKEN` and uncomment the `os.environ` line below if anonymous Hugging Face downloads rate-limit.
3. Run the notebook cells in [`m3_smoke.ipynb`](m3_smoke.ipynb), or paste these commands into cells:

```python
import os, subprocess
REPO_DIR = "/kaggle/working/diffinspect"
# os.environ["HF_TOKEN"] = "<secret>"   # optional
subprocess.run(["git", "clone", "https://github.com/umran666/diffinspect.git", REPO_DIR], check=True)
subprocess.run(["git", "-C", REPO_DIR, "checkout", "main"], check=True)  # after this PR merges; or pass the merge SHA
subprocess.run(["pip", "install", "-q", "-e", REPO_DIR], check=True)
subprocess.run([
    "python", "examples/m3_smoke/run_smoke.py",
    "--config", "examples/m3_smoke/config.json",
    "--out", "/kaggle/working/m3_smoke_results",
    "--device", "cuda",
    "--resume",
], cwd=REPO_DIR, check=True)
```

`--resume` is the default. If the session disconnects, rerun the same command with the same `--out` directory: completed baselines and each completed site JSON are loaded and only missing sites are rerun. Partial progress is saved after every site in `<arm>/summary.partial.json` and `<arm>/sites/*.json`.

## Output files to send back

From `/kaggle/working/m3_smoke_results/`:

- **Required four files** (compact report package):
  1. `run_summary.json` — arm/site flip summaries, images per role, seconds/image, peak VRAM, and the corrected M3a budget estimate.
  2. `provenance.json` — pinned revisions, local full SHA-256 values, verification status.
  3. `weight_diff_summary.json` — `r` and all changed tensors with L2 norms/relative changes.
  4. `contact_sheet_base_tuned.png` — base vs church contact sheet for the 20 prompts.
- **Optional detail** (for image-level audit): `full_esdx_church/arm_summary.json`, `meaningful_null/arm_summary.json`, `sd14_vs_sd14/arm_summary.json`, and `<arm>/sites/*.json` (full image paths per case/role). All PNGs live under `<arm>/run/images/`.

In Python on Kaggle you can package the required files:

```python
import zipfile
out = "/kaggle/working/m3_smoke_results"
with zipfile.ZipFile("/kaggle/working/m3_smoke_report.zip", "w") as z:
    for name in ["run_summary.json", "provenance.json", "weight_diff_summary.json", "contact_sheet_base_tuned.png"]:
        z.write(f"{out}/{name}", name)
```
