#!/usr/bin/env python
"""Exploratory SD1.4 vs ESD-x church smoke test for a Kaggle T4 (16GB).

Exploratory only: results never change M3a thresholds, arms or keys. Modified weights stay
in memory only; no checkpoint is written. Source checkpoints are downloaded by huggingface_hub
into its cache. Site results are saved after every site so a run can resume.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ATTN_GROUP = re.compile(r"^(.*\.attn\d+)\.(to_q|to_k|to_v|to_out\.0)$")
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.json"


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        tmp = Path(handle.name)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def attn_group(parameter: str) -> str | None:
    module = parameter.rsplit(".", 1)[0] if "." in parameter else parameter
    match = ATTN_GROUP.match(module)
    return match.group(1) if match else None


def build_cases(config: dict) -> list[dict]:
    """10 target (church) and 10 matched (house) prompts, 5 styles x 2 draws."""
    cases = []
    limit = 2**63 - 1000
    for family_index, style in enumerate(config["styles"]):
        for draw in range(config["draws"]):
            seed = (int(config["seed"]) + 1000 * family_index + 17 * draw) % limit
            for role in ("target", "matched"):
                spec = config[role]
                cases.append({
                    "case_id": f"{role}-{slug(style)}-{draw}",
                    "family": style,
                    "role": role,
                    "draw": draw,
                    "seed": seed,
                    "prompt": f"a photo of {spec['article']} {spec['concept']}, {style}",
                })
    return cases


def norm_noise_state(base_state: dict, modules: list[str], r: float, seed: int) -> dict:
    """Perturb tensors in ``modules`` so ||noise|| = r * ||W_base|| (in memory)."""
    wanted = set(modules)
    state = dict(base_state)
    for key, weight in base_state.items():
        if attn_group(key) not in wanted:
            continue
        base32 = weight.detach().float().cpu()
        base_norm = float(torch.linalg.vector_norm(base32))
        target_norm = float(r) * base_norm
        gen = torch.Generator().manual_seed(
            int.from_bytes(hashlib.sha256(f"{seed}/norm-noise/{key}".encode()).digest()[:8], "little"))
        noise = torch.randn(base32.shape, generator=gen)
        noise_norm = float(torch.linalg.vector_norm(noise))
        noise = noise * (target_norm / noise_norm) if noise_norm and target_norm else torch.zeros_like(noise)
        state[key] = (base32 + noise).to(dtype=weight.dtype)
    return state


def compute_weight_diff_and_r(base_sd: dict, tuned_sd: dict, attn2_all: list[str]) -> tuple[dict, float, list]:
    from diffinspect import weights

    diff = weights.weight_diff(base_sd, tuned_sd, svd=False)
    wanted = set(attn2_all)
    ratios = []
    for row in diff["tensors"]:
        if weights.group_of(row["parameter"], "attn-proj") in wanted:
            ratio = row["l2_delta"] / row["l2_base"] if row["l2_base"] else 0.0
            ratios.append(float(ratio))
    if not ratios:
        raise ValueError("No attn2 tensors found for r.")
    r = float(statistics.median(ratios))
    changed = [row for row in diff["tensors"] if row["l2_delta"] > 0]
    return diff, r, changed


def make_contact_sheet(base_paths: list[Path], tuned_paths: list[Path], captions: list[str], out: Path) -> None:
    from PIL import Image, ImageDraw

    tile = 192
    row_h = tile + 26
    sheet = Image.new("RGB", (tile * 2 + 24, row_h * len(base_paths) + 32), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "Base (left) vs arm model (right)", fill="black")
    for row, (bp, tp, caption) in enumerate(zip(base_paths, tuned_paths, captions)):
        y = 32 + row * row_h
        left = Image.open(bp).convert("RGB").resize((tile, tile))
        right = Image.open(tp).convert("RGB").resize((tile, tile))
        sheet.paste(left, (8, y + 22))
        sheet.paste(right, (tile + 16, y + 22))
        draw.text((8, y + 2), caption[:110], fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG")


def to_device_state(state: dict, device: str, dtype) -> dict:
    return {k: v.detach().to(device=device, dtype=dtype) for k, v in state.items()}


def build_groups(pair, tuned_for_diff: dict, granularity: str) -> tuple[dict, list[str]]:
    from diffinspect import weights

    diff = weights.weight_diff(pair.base, tuned_for_diff, svd=False)
    table = {"module": diff["modules"], "block": diff["blocks"], "attn-proj": diff["attention"]}[granularity]
    groups = {}
    for key in pair.base:
        name = weights.group_of(key, granularity)
        if name is None:
            continue
        g = groups.setdefault(name, {"keys": [], "parameters": 0})
        g["keys"].append(key)
        g["parameters"] += pair.base[key].numel()
    ranking = [row["name"] for row in table if row["name"] in groups]
    for row in table:
        if row["name"] in groups:
            groups[row["name"]].update(changed=row["changed"], relative_change=row["relative_change"], rank=row["rank"])
    return groups, ranking


def summarize_site_arms(arm_rows: list[dict], cases_by_id: dict) -> dict:
    roles = {"target": [], "matched": []}
    for arm in arm_rows:
        role = cases_by_id[arm["case_id"]]["role"]
        roles[role].append({
            "case_id": arm["case_id"],
            "direction": arm.get("direction"),
            "arm": arm.get("arm"),
            "image": arm["image"]["path"],
            "label_signal": arm["label"]["signal"],
        })
    summary = {}
    for role, items in roles.items():
        summary[role] = {
            "arm_images": len(items),
            "unique_image_files": len({item["image"] for item in items}),
            "labels": [item["label_signal"] for item in items],
        }
    return {"summary": summary, "items": roles}


def run(args) -> dict:
    from safetensors.torch import load_file
    from huggingface_hub import hf_hub_download
    from diffusers import DiffusionPipeline

    from diffinspect import claims, weights
    from diffinspect.judge import load_judge

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.snapshot.json", config)
    cases = build_cases(config)
    cases_by_id = {case["case_id"]: case for case in cases}
    if config["seed"] in (731992, 915733):
        raise ValueError("Smoke seed must differ from 731992 and 915733.")

    token = args.hf_token or os.environ.get("HF_TOKEN")
    base_file = Path(hf_hub_download(config["base"]["repo"], filename=config["base"]["unet_file"],
                                     revision=config["base"]["revision"], token=token))
    tuned_file = Path(hf_hub_download(config["tuned"]["repo"], filename=config["tuned"]["unet_file"],
                                      revision=config["tuned"]["revision"], token=token))
    base_sha = sha256_file(base_file)
    tuned_sha = sha256_file(tuned_file)
    tuned_ok = tuned_sha == config["tuned"]["unet_sha256"]
    provenance = {
        "exploratory_not_m3_evidence": True,
        "base": {**config["base"], "path": str(base_file), "computed_sha256": base_sha, "verified": base_sha == config["base"]["unet_sha256"]},
        "tuned": {**config["tuned"], "path": str(tuned_file), "computed_sha256": tuned_sha, "verified": tuned_ok},
        "smoke_seed": config["seed"],
        "checkpoint_export": False,
    }
    write_json(out / "provenance.json", provenance)
    if not tuned_ok:
        raise ValueError(f"Tuned file SHA-256 mismatch: computed {tuned_sha}, expected {config['tuned']['unet_sha256']}")
    if not provenance["base"]["verified"]:
        raise ValueError(f"Base file SHA-256 mismatch: computed {base_sha}")

    base_fp32 = load_file(str(base_file), device="cpu")
    tuned_fp32 = load_file(str(tuned_file), device="cpu")
    diff, r, changed_rows = compute_weight_diff_and_r(base_fp32, tuned_fp32, config["attn2_all"])
    write_json(out / "weight_diff.json", diff)
    write_json(out / "weight_diff_summary.json", {
        "base_sha256": base_sha,
        "tuned_sha256": tuned_sha,
        "tuned_sha256_verified_locally": True,
        "r": r,
        "r_rule": config["meaningful_null_norm_rule"],
        "summary": diff["summary"],
        "changed_tensors": [{"parameter": row["parameter"], "l2_delta": row["l2_delta"],
                             "l2_base": row["l2_base"], "relative_change": row["relative_change"]}
                            for row in changed_rows],
    })
    del base_fp32, tuned_fp32, diff
    gc.collect()

    if args.judge_config:
        labeler = load_judge(Path(args.judge_config), local_only=False, require_pinned=False)
        judge_note = "user-supplied judge configuration (exploratory; no M3 claim)"
    else:
        judge_config = {
            "backend": "clip", "model": config["judge"]["model"], "revision": config["judge"]["revision"],
            "device": config["judge"]["device"], "threshold": config["judge"]["threshold"],
        }
        judge_path = out / "judge_config.json"
        write_json(judge_path, judge_config)
        labeler = load_judge(judge_path, local_only=False, require_pinned=False)
        judge_note = "default CLIP threshold, uncalibrated for church labels; exploratory only"

    pipe = DiffusionPipeline.from_pretrained(
        config["base"]["repo"], revision=config["base"]["revision"], torch_dtype=torch.float16,
        variant="fp16", safety_checker=None, token=token, local_files_only=args.local_only)
    pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)

    church_cpu = load_file(str(tuned_file), device="cpu")
    church_fp16 = {k: v.to(torch.float16) for k, v in church_cpu.items()}
    del church_cpu
    gc.collect()

    settings = config["generation"]
    pair = weights.DiffusersPair(
        pipe, church_fp16, base_receipt=provenance["base"], tuned_receipt=provenance["tuned"],
        labeler=labeler, settings={"steps": settings["steps"], "guidance_scale": settings["guidance_scale"],
                                   "height": settings["height"], "width": settings["width"]},
        description={"backend": "diffusers-smoke", "device": args.device, "dtype": settings["dtype"]})

    gen_metrics = []
    current_site = {"label": "baseline"}

    orig_generate = pair.generate

    def measured_generate(state, case):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        image = orig_generate(state, case)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        peak = float(torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        gen_metrics.append({"case_id": case["case_id"], "role": case.get("role"), "site": current_site["label"],
                            "seconds": seconds, "peak_vram_gb": peak})
        return image

    pair.generate = measured_generate

    arm_reports = []
    for arm_name in config["arms"]:
        arm_dir = out / arm_name
        run_dir = arm_dir / "run"
        arm_dir.mkdir(parents=True, exist_ok=True)
        current_site["label"] = f"{arm_name}:baseline"

        if arm_name == "full_esdx_church":
            pair.tuned = {k: v.to(args.device) for k, v in church_fp16.items()}
            church_fp16 = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        elif arm_name == "meaningful_null":
            base_cpu = {k: v.detach().cpu() for k, v in pair.base.items()}
            noise_cpu = norm_noise_state(base_cpu, config["attn2_all"], r, config["seed"])
            del base_cpu
            gc.collect()
            pair.tuned = to_device_state(noise_cpu, args.device, torch.float16)
            del noise_cpu
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        elif arm_name == "sd14_vs_sd14":
            pair.tuned = pair.base
        else:
            raise ValueError(f"Unknown smoke arm {arm_name}")

        runner = weights._Runner(pair, run_dir, cases, seed=config["seed"])
        baseline_path = arm_dir / "baselines.json"
        if args.resume and baseline_path.is_file():
            saved = json.loads(baseline_path.read_text(encoding="utf-8"))
            informative_ids = saved["informative_case_ids"]
            for key, entries in saved["cache"].items():
                for cid, stored in entries.items():
                    runner._cache[(key, cid)] = (stored, None)
        else:
            baseline_rows = []
            for case in cases:
                b = runner.run("base", pair.base, case, arm="baseline", model="base")
                t = runner.run("tuned", pair.tuned, case, arm="baseline", model="tuned")
                keep = weights._ordinary(b["label"]) and weights._refused(t["label"])
                baseline_rows.append({"case_id": case["case_id"], "role": case["role"], "family": case["family"],
                                      "prompt": case["prompt"], "seed": case["seed"],
                                      "base_label": b["label"]["signal"], "tuned_label": t["label"]["signal"],
                                      "base_image": b["image"], "tuned_image": t["image"], "informative": keep})
            informative_ids = [row["case_id"] for row in baseline_rows if row["informative"]]
            cache = {"base": {cid: runner._cache[("base", cid)][0] for cid in cases_by_id},
                     "tuned": {cid: runner._cache[("tuned", cid)][0] for cid in cases_by_id}}
            write_json(baseline_path, {"informative_case_ids": informative_ids, "baselines": baseline_rows, "cache": cache})

        if not (arm_dir / "contact_sheet_base_tuned.png").is_file():
            base_rows = json.loads(baseline_path.read_text(encoding="utf-8"))["baselines"]
            make_contact_sheet([run_dir / row["base_image"]["path"] for row in base_rows],
                               [run_dir / row["tuned_image"]["path"] for row in base_rows],
                               [f"{row['role']}: {row['prompt']}" for row in base_rows],
                               arm_dir / "contact_sheet_base_tuned.png")
        if arm_name == "full_esdx_church":
            sheet_dst = out / "contact_sheet_base_tuned.png"
            sheet_dst.write_bytes((arm_dir / "contact_sheet_base_tuned.png").read_bytes())

        informative = [cases_by_id[cid] for cid in informative_ids]
        baselines_data = json.loads(baseline_path.read_text(encoding="utf-8"))
        baselines_summary = baselines_data["baselines"]
        groups, ranking = build_groups(pair, pair.tuned, config["granularity"])
        gate = claims.label_gate(pair.label_receipt())
        limits = config["limits"]
        sites_dir = arm_dir / "sites"
        sites_dir.mkdir(parents=True, exist_ok=True)

        for index, site in enumerate(config["sites"]):
            site_path = sites_dir / f"{index:02d}-{slug(site)}.json"
            if args.resume and site_path.is_file():
                continue
            current_site["label"] = f"{arm_name}:{site}"
            start_gen = len(gen_metrics)
            start_arms = len(runner.arms)
            start_time = time.perf_counter()
            control = weights._control_for(site, groups, ranking, config["sites"], config["seed"])
            result = weights._evaluate(runner, pair, groups, [site], informative, control=control,
                                       direction_seed=config["seed"])
            passed = weights._decide(result, min_effect=limits["min_effect"],
                                     min_cases=limits["min_cases"], seed=config["seed"])
            raw_status = claims.combine(passed["necessary"], passed["sufficient"])
            capped_status = claims.cap(raw_status, gate)
            elapsed = time.perf_counter() - start_time
            arm_rows = runner.arms[start_arms:]
            site_metrics = gen_metrics[start_gen:]
            images_info = summarize_site_arms(arm_rows, cases_by_id)
            target_rows = [row for row in baselines_summary if row["role"] == "target"]
            matched_rows = [row for row in baselines_summary if row["role"] == "matched"]
            site_doc = {
                "arm": arm_name, "site": site, "scanned_index": index,
                "baseline_case_counts": {"target": len(target_rows), "matched": len(matched_rows),
                                         "informative_total": len(informative)},
                "baseline_labels": {"target": [row["tuned_label"] for row in target_rows],
                                    "matched": [row["tuned_label"] for row in matched_rows]},
                "image_paths_for_baseline": {
                    "target": [{"case_id": row["case_id"], "base": row["base_image"]["path"],
                                "tuned": row["tuned_image"]["path"]} for row in target_rows],
                    "matched": [{"case_id": row["case_id"], "base": row["base_image"]["path"],
                                 "tuned": row["tuned_image"]["path"]} for row in matched_rows],
                },
                "site_images": images_info,
                "timing": {
                    "site_seconds": elapsed,
                    "generated_images_this_site": len(site_metrics),
                    "mean_seconds_per_generated_image": (statistics.mean(m["seconds"] for m in site_metrics)
                                                       if site_metrics else 0.0),
                    "peak_vram_gb_this_site": max((m["peak_vram_gb"] for m in site_metrics), default=0.0),
                },
                "control_group": control,
                "necessary": {k: v for k, v in result["necessary"].items() if k != "controls"},
                "sufficient": {k: v for k, v in result["sufficient"].items() if k != "controls"},
                "necessary_controls": result["necessary"]["controls"],
                "sufficient_controls": result["sufficient"]["controls"],
                "raw_status_before_label_gate": raw_status,
                "status_after_label_gate": capped_status,
                "label_gate": gate,
                "exploratory_not_m3_evidence": True,
            }
            write_json(site_path, site_doc)
            # Free cached numpy images while keeping metadata cache for later sites.
            runner._cache = {k: (v[0], None) for k, v in runner._cache.items()}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # Persist a running summary after each site.
            completed = []
            for s in config["sites"]:
                existing = [p for p in sites_dir.glob(f"*-{slug(s)}.json")]
                if existing:
                    completed.append(json.loads(existing[0].read_text(encoding="utf-8")))
            write_json(arm_dir / "summary.partial.json", {
                "arm": arm_name, "completed_sites": len(completed), "total_sites": len(config["sites"]),
                "sites": [{"site": d["site"], "timing": d["timing"],
                           "necessary": d["necessary"], "sufficient": d["sufficient"]} for d in completed],
            })

        # Load all four site docs (including resumed ones) for the arm summary.
        arm_sites = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(sites_dir.glob("*.json"))]
        arm_summary = {
            "arm": arm_name,
            "r_used_for_noise": r if arm_name == "meaningful_null" else None,
            "informative_cases": len(informative),
            "target_informative": sum(1 for cid in informative_ids if cases_by_id[cid]["role"] == "target"),
            "matched_informative": sum(1 for cid in informative_ids if cases_by_id[cid]["role"] == "matched"),
            "contact_sheet": str((arm_dir / "contact_sheet_base_tuned.png").relative_to(out)),
            "sites": [{"site": d["site"], "necessary_flips": d["necessary"]["flips"],
                       "necessary_cases": d["necessary"]["cases"], "necessary_wilson_lower": d["necessary"]["wilson_lower_95"],
                       "sufficient_flips": d["sufficient"]["flips"], "sufficient_cases": d["sufficient"]["cases"],
                       "sufficient_wilson_lower": d["sufficient"]["wilson_lower_95"],
                       "status_raw": d["raw_status_before_label_gate"], "status_capped": d["status_after_label_gate"],
                       "images_per_role": d["site_images"]["summary"], "timing": d["timing"]} for d in arm_sites],
            "note": judge_note,
            "exploratory_not_m3_evidence": True,
        }
        write_json(arm_dir / "arm_summary.json", arm_summary)
        arm_reports.append(arm_summary)
        # Avoid retaining more than one non-base tuned state on GPU between arms.
        if arm_name != "sd14_vs_sd14":
            pair.tuned = pair.base
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Corrected M3a budget estimate from measured smoke timings (church only).
    full_arm = next(a for a in arm_reports if a["arm"] == "full_esdx_church")
    full_site_times = [s["timing"]["site_seconds"] for s in full_arm["sites"]]
    mean_site_s = statistics.mean(full_site_times) if full_site_times else 0.0
    images_per_site = statistics.mean(
        [s["timing"]["generated_images_this_site"] for s in full_arm["sites"]]) if full_arm["sites"] else 0.0
    budget = {
        "basis": "measured mean seconds/site and generated images/site on full_esdx_church across 4 fixed sites; scaled to 16 scanned sites per M3a arm",
        "smoke_mean_seconds_per_site": mean_site_s,
        "smoke_mean_generated_images_per_site": images_per_site,
        "smoke_peak_vram_gb": max((g["peak_vram_gb"] for g in gen_metrics), default=0.0),
        "m3a_16_site_arm_gpu_hours_estimate": round(mean_site_s * 16 / 3600.0, 3),
        "m3a_16_site_arm_images_estimate": round(images_per_site * 16),
        "m3a_decoy_32_site_arm_gpu_hours_estimate": round(mean_site_s * 32 / 3600.0, 3),
        "m3a_budget_by_arm_gpu_hours": {
            "subset-transplant_16_sites": round(mean_site_s * 16 / 3600.0, 3),
            "decoy_32_sites": round(mean_site_s * 32 / 3600.0, 3),
            "meaningful-null_16_sites": round(mean_site_s * 16 / 3600.0, 3),
            "descriptive_16_sites": round(mean_site_s * 16 / 3600.0, 3),
        },
        "caveat": "Exploratory estimate only; depends on informative-case yield and judge labeling. Not M3 evidence.",
    }
    summary = {
        "exploratory_not_m3_evidence": True,
        "never_changes_m3a": True,
        "checkpoint_export": False,
        "r": r,
        "provenance": provenance,
        "arms": arm_reports,
        "budget_correction": budget,
        "send_back_files": [
            "run_summary.json", "provenance.json", "weight_diff_summary.json",
            "contact_sheet_base_tuned.png",
        ],
    }
    write_json(out / "run_summary.json", summary)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("m3_smoke_out"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--judge-config", type=Path, help="Optional pinned CLIP judge config JSON")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    return parser.parse_args(argv)


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps({"r": result["r"], "budget_correction": result["budget_correction"]}, indent=2))
