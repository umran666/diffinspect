"""Run one weight-diff, weight-patch or calibrate-judge command on a Modal T4 and download its results.

modal run scripts/modal_weight_patch.py --out results/esdx-church/modal \
  --command "weight-diff --benchmark --base ... --out RESULT/weight_diff.json" \
  [--inputs examples/diffinspect/church_prompts.jsonl,results/judge]

RESULT is the remote result directory. Every path listed in --inputs is uploaded under INPUT/.
The receipt records the argv, GPU, package versions and the inspector's source hashes.
"""

from __future__ import annotations

import hashlib
import io
import json
import shlex
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path, PurePosixPath

import modal

RUNTIME = "pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime"
ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ("weight-diff", "weight-patch", "verify-weights", "calibrate-judge", "judge-labels")


def source_hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / "diffinspect").glob("*.py"))}


def remote_argv(command: str, result: str, inputs: str) -> list[str]:
    argv = shlex.split(command)
    if not argv or argv[0] not in COMMANDS:
        raise ValueError(f"The command must start with one of: {', '.join(COMMANDS)}.")
    return [sys.executable, "-m", "diffinspect",
            *(a.replace("RESULT", result).replace("INPUT", inputs) for a in argv)]


def pack(paths):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in paths:
            path = Path(path)
            files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
            for file in files:
                name = file.name if path.is_file() else f"{path.name}/{file.relative_to(path).as_posix()}"
                archive.write(file, name)
    return buffer.getvalue()


app = modal.App("diffinspect-weight-patch", include_source=False)
image = (
    modal.Image.from_registry(RUNTIME)
    .pip_install("diffusers==0.41.0", "transformers==5.19.0", "huggingface-hub==1.33.0", "accelerate==1.15.0",
                 "safetensors>=0.4", "scipy>=1.12", "Pillow>=10")
    .env({"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
          "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root"})
)
if modal.is_local() and Path(__file__).resolve().parent.name == "scripts":
    for source in sorted((ROOT / "diffinspect").glob("*.py")):
        image = image.add_local_file(source, "/root/" + source.relative_to(ROOT).as_posix())


@app.function(image=image, gpu="T4", memory=(16384, 16384), timeout=4 * 3600, retries=0, include_source=False)
def run_gpu(command: str, inputs: bytes, expected_hashes: dict):
    import torch

    started = time.perf_counter()
    sources = source_hashes(Path("/root"))
    if sources != expected_hashes:
        raise RuntimeError("The mounted inspector sources differ from the local sources.")
    with tempfile.TemporaryDirectory() as work:
        result, staged = Path(work) / "result", Path(work) / "input"
        result.mkdir()
        staged.mkdir()
        with zipfile.ZipFile(io.BytesIO(inputs)) as archive:
            archive.extractall(staged)
        argv = remote_argv(command, str(result), str(staged))
        receipt = {"started_utc": datetime.now(timezone.utc).isoformat(), "gpu": torch.cuda.get_device_name(0),
                   "runtime_image": RUNTIME, "argv": argv, "source_sha256": sources,
                   "packages": {p: metadata.version(p) for p in ("torch", "transformers", "diffusers")}}
        completed = subprocess.run(argv, cwd="/root")
        receipt["exit_code"] = completed.returncode
        receipt["wall_seconds"] = round(time.perf_counter() - started, 3)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for path in sorted(result.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(result).as_posix())
        return receipt, buffer.getvalue()


@app.local_entrypoint()
def main(command: str, out: str = "results/diffinspect/modal-weights", inputs: str = ""):
    from diffinspect.records import atomic_write, json_bytes

    remote_argv(command, "RESULT", "INPUT")
    receipt, archive = run_gpu.remote(command, pack([p for p in inputs.split(",") if p]), source_hashes(ROOT))
    target = Path(out).resolve()
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for name in z.namelist():
            relative = PurePosixPath(name)
            path = target.joinpath(*relative.parts).resolve()
            if relative.is_absolute() or not path.is_relative_to(target):
                raise ValueError("Invalid artifact path in GPU result.")
            atomic_write(path, z.read(name))
    atomic_write(target / "gpu-receipt.json", json_bytes(receipt))
    print(json.dumps({"receipt": str(target / "gpu-receipt.json"), "exit_code": receipt["exit_code"]}))
    if receipt["exit_code"]:
        raise RuntimeError(f"diffinspect exited with status {receipt['exit_code']}. See the receipt and app logs.")
