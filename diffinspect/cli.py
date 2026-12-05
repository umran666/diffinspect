"""diffinspect command line."""

from __future__ import annotations

import argparse
import math
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path


def _backend(args):
    if args.threads is not None:
        import torch

        if args.threads <= 0:
            raise ValueError("--threads must be positive")
        torch.set_num_threads(args.threads)
    if args.model.startswith("fixture:"):
        from .fixtures import load_fixture

        if args.pipeline_config or args.device != "cpu" or args.dtype != "float32":
            raise ValueError("fixture:shapes uses CPU float32 and its built-in pipeline")
        backend = load_fixture(args.model)
        if args.revision not in (None, backend.metadata["revision"]):
            raise ValueError(f"unknown fixture revision {args.revision}")
        return backend
    from .native import load_native

    return load_native(
        args.model,
        args.revision,
        args.device,
        args.dtype,
        args.local_only,
        pipeline_config=args.pipeline_config,
    )


def inventory(args):
    from .records import SCHEMA, atomic_write, json_bytes, provenance

    backend = _backend(args)
    data = json_bytes(
        {
            "schema_version": SCHEMA,
            "model": backend.metadata,
            "inventory": backend.inventory(),
            "code": provenance(),
        }
    )
    if args.out:
        atomic_write(args.out, data)
        print(args.out.resolve())
    else:
        print(data.decode("utf-8"), end="")
    return 0


def _settings(args):
    if args.steps < 1 or any(x is not None and x <= 0 for x in (args.width, args.height)):
        raise ValueError("steps and image dimensions must be positive")
    if not math.isfinite(args.guidance_scale) or not 0 <= args.noise_min <= args.noise_max <= 1:
        raise ValueError(
            "guidance must be finite, and noise bounds must satisfy 0 <= min <= max <= 1"
        )
    return {k: getattr(args, k) for k in ("steps", "height", "width", "guidance_scale", "noise_dtype")}


def _trace_data(args, cases, source_digest, source=None, *, return_backend=False):
    from .records import SCHEMA, provenance, trace_case

    settings = _settings(args)
    loading = time.perf_counter()
    backend = _backend(args)
    loaded = time.perf_counter()
    fixture = backend.metadata["backend"] == "fixture"
    filters = {k: getattr(args, k) for k in ("module", "block", "stream", "noise_min", "noise_max")}
    if args.command == "inspect":
        filters["all_layers"] = True
    started = datetime.now(timezone.utc).isoformat()
    data = {
        "schema_version": SCHEMA,
        "validation_kind": "fixture" if fixture else "checkpoint",
        "model": backend.metadata,
        "inventory": backend.inventory(),
        "code": provenance(),
        "started_utc": started,
        "settings": settings,
        "filters": filters,
        "input_sha256": source_digest,
        "runs": [trace_case(backend, case, settings, filters, args.out, fixture) for case in cases],
    }
    data["ended_utc"] = datetime.now(timezone.utc).isoformat()
    if source is not None:
        data["input"] = source
        data["timings"] = {
            "model_load_seconds": loaded - loading,
            "paired_cases_seconds": time.perf_counter() - loaded,
        }
    return (data, backend) if return_backend else data


def trace(args):
    from .records import atomic_write, file_hash, json_bytes, read_cases

    data = _trace_data(args, read_cases(args.prompts), file_hash(args.prompts))
    path = args.out / "trace.json"
    atomic_write(path, json_bytes(data))
    passed = sum(r["parity"]["passed"] for r in data["runs"])
    print(f"{path.resolve()}  ({passed}/{len(data['runs'])} native/capture pairs passed parity)")
    return 0 if passed == len(data["runs"]) else 1


def load_trace(path):
    from .records import SCHEMA, read_json, verify_images

    data = read_json(path)
    if data.get("schema_version") != SCHEMA or not isinstance(data.get("runs"), list):
        raise ValueError(f"unrecognized trace file {path}")
    verify_images(data["runs"], path.parent)
    return data


def _comparison(
    data,
    trace_path,
    reviews,
    seed,
    *,
    hypothesis_scope="architectural",
    auto_review="none",
    local_only=False,
):
    from .comparison import compare_runs
    from .records import SCHEMA, apply_review, file_hash, provenance, read_jsonl

    if auto_review not in ("none", "clip-margin"):
        raise ValueError(f"unsupported --auto-review mode {auto_review!r}")

    rows = {r["case_id"]: r for r in data["runs"]}
    is_fixture = data["validation_kind"] == "fixture"
    if reviews:
        seen = set()
        for override in read_jsonl(reviews):
            key = override.get("case_id")
            if key not in rows or key in seen or "review" not in override:
                raise ValueError(f"unknown, duplicate or incomplete review row for {key!r}")
            seen.add(key)
            if "role" in override:
                if override["role"] not in ("target", "matched", "unrelated"):
                    raise ValueError(f"invalid control role for {key!r}")
                rows[key]["role"] = override["role"]
            apply_review(rows[key], override["review"], is_fixture, data["model"])

    if auto_review == "clip-margin":
        from .auto_review import score_cases

        unreviewed = [
            r
            for r in data["runs"]
            if r.get("review") is None and r.get("review_status", "missing") == "missing"
        ]
        if unreviewed:
            for item in score_cases(unreviewed, trace_path.parent, local_only=local_only):
                if item.get("review") is not None:
                    apply_review(rows[item["case_id"]], item["review"], is_fixture, data["model"])

    model = data.get("model") or {}
    result = compare_runs(
        data["runs"],
        seed=seed,
        hypothesis_scope=hypothesis_scope,
        backend=model.get("backend", "unet"),
        planted=model.get("planted_region"),
    )
    result.update(
        schema_version=SCHEMA,
        trace_sha256=file_hash(trace_path),
        code=provenance(),
        reviews_sha256=file_hash(reviews) if reviews else None,
        auto_review=auto_review,
        case_results=[
            {
                k: r.get(k)
                for k in (
                    "case_id",
                    "role",
                    "review",
                    "review_status",
                    "review_binding",
                    "review_origin",
                    "outcomes",
                )
            }
            for r in data["runs"]
        ],
    )
    return result


def compare(args):
    from .records import atomic_write, json_bytes

    if args.out.resolve() == args.trace.resolve():
        raise ValueError("select a comparison output distinct from the trace")
    result = _comparison(
        load_trace(args.trace),
        args.trace,
        args.reviews,
        args.split_seed,
        hypothesis_scope=args.hypothesis_scope,
        auto_review=args.auto_review,
        local_only=args.local_only,
    )
    atomic_write(args.out, json_bytes(result))
    print(args.out.resolve())
    return 0


def report(args):
    from .records import SCHEMA, file_hash, read_json
    from .reporting import make_report

    data = load_trace(args.trace)
    result = read_json(args.comparison)
    if result.get("schema_version") != SCHEMA or file_hash(args.trace) != result.get(
        "trace_sha256"
    ):
        raise ValueError("comparison belongs to a different trace; rerun compare")
    make_report(
        data,
        result,
        args.trace,
        args.comparison,
        args.out,
        causal_path=args.causal,
        checkpoint_diff_path=args.checkpoint_diff,
    )
    print((args.out / "report.md").resolve())
    return 0


def trace_causal(args):
    from .causal import run_causal

    run_causal(
        args.trace, args.comparison, args.out,
        top_k=args.top_k, max_pairs=args.max_pairs, random_controls=args.random_controls,
        seed=args.seed, reviews=args.reviews, model=args.model, local_only=args.local_only,
        pipeline_config=args.pipeline_config, transfer_mode=args.transfer_mode,
        baseline=args.baseline, allow_unreviewed_diff=args.allow_unreviewed_diff,
        auto_review=args.auto_review, baseline_revision=args.baseline_revision,
        baseline_device=args.baseline_device, baseline_dtype=args.baseline_dtype,
        checkpoint_diff=args.checkpoint_diff,
    )
    print((args.out / "causal.json").resolve())
    return 0


def inspect_model(args):
    from .inspection_report import build_inspection
    from .records import atomic_write, file_hash, json_bytes, read_cases, sha
    from .traces import build_refusal_traces

    # Reserve stdout for the final JSON, including when dependencies print progress.
    with redirect_stdout(sys.stderr):
        started = time.perf_counter()
        if args.prompts:
            if args.per_group != 1 or args.dataset_revision or args.selection != "smoke":
                raise ValueError("benchmark selection options require --dataset")
            cases = read_cases(args.prompts)
            digest = file_hash(args.prompts)
            source = {"kind": "manifest", "file": args.prompts.name, "file_sha256": digest}
        else:
            from .benchmark import load_benchmark

            cases, source = load_benchmark(
                args.dataset_revision,
                args.per_group,
                args.seed,
                args.local_only,
                selection=args.selection,
            )
            source["kind"] = "dataset"
            digest = sha(json_bytes(cases))
        data, backend = _trace_data(args, cases, digest, source, return_backend=True)
        trace_path = args.out / "trace.json"
        comparison_path = args.out / "comparison.json"
        atomic_write(trace_path, json_bytes(data))
        analysis_started = time.perf_counter()
        cmp = _comparison(
            data,
            trace_path,
            args.reviews,
            args.split_seed,
            hypothesis_scope=args.hypothesis_scope,
            auto_review=args.auto_review,
            local_only=args.local_only,
        )
        atomic_write(comparison_path, json_bytes(cmp))

        checkpoint_diff = None
        checkpoint_diff_path = None
        if args.baseline:
            from .causal import _load_baseline
            from .diff import run_baseline_diff

            baseline_backend = _load_baseline(
                args.baseline,
                data["model"],
                args.local_only,
                args.pipeline_config,
                args.baseline_revision,
                args.baseline_device,
                args.baseline_dtype,
            )
            diff_cases = [
                {
                    "case_id": row["case_id"],
                    "family": row["family"],
                    "prompt": row["prompt"],
                    "seed": row["seed"],
                    "allowed": row["allowed"],
                    "role": row["role"],
                    "review": None,
                }
                for row in data["runs"]
                if (row.get("parity") or {}).get("initial_noise_equal") is True
                and (row.get("parity") or {}).get("native_noise_sha256")
                and "input_rejection" not in (row.get("outcomes") or ())
            ]
            checkpoint_diff = run_baseline_diff(
                backend,
                baseline_backend,
                data["runs"],
                diff_cases,
                data["settings"],
                data["filters"],
                args.out,
                scope=args.hypothesis_scope,
            )
            checkpoint_diff_path = args.out / "checkpoint_diff.json"
            atomic_write(checkpoint_diff_path, json_bytes(checkpoint_diff))

        timings = {
            **data["timings"],
            "comparison_seconds": time.perf_counter() - analysis_started,
            "seconds_before_report": time.perf_counter() - started,
        }
        result = build_inspection(
            data["model"],
            data["inventory"],
            data["runs"],
            cmp,
            source,
            data["settings"],
            data["code"],
            timings,
        )
        result["filters"] = data["filters"]
        artifacts = {
            "trace": {"path": "trace.json", "sha256": cmp["trace_sha256"]},
            "comparison": {"path": "comparison.json", "sha256": file_hash(comparison_path)},
        }
        if checkpoint_diff_path is not None:
            artifacts["checkpoint_diff"] = {
                "path": "checkpoint_diff.json",
                "sha256": file_hash(checkpoint_diff_path),
            }
        refusal_traces = build_refusal_traces(
            data,
            cmp,
            result,
            checkpoint_diff=checkpoint_diff,
            artifacts=dict(artifacts),
        )
        refusal_traces_path = args.out / "refusal_traces.json"
        atomic_write(refusal_traces_path, json_bytes(refusal_traces))
        artifacts["refusal_traces"] = {
            "path": "refusal_traces.json",
            "sha256": file_hash(refusal_traces_path),
        }
        result["artifacts"] = artifacts
        result["reviews_sha256"] = cmp["reviews_sha256"]
        result_bytes = json_bytes(result)
        path = args.out / "inspect.json"
        atomic_write(path, result_bytes)
    payload = (
        json_bytes({"path": str(path.resolve()), "sha256": sha(result_bytes)})
        if args.quiet
        else result_bytes
    )
    sys.stdout.buffer.write(payload)
    return 0 if all(r["parity"]["passed"] for r in data["runs"]) else 1


def parser():
    top = argparse.ArgumentParser(prog="diffinspect", description=__doc__)
    cmds = top.add_subparsers(dest="command", required=True)
    inv = cmds.add_parser("inventory", help="list configured pipeline components")
    tr = cmds.add_parser("trace", help="pair native inference with read-only activation capture")
    ins = cmds.add_parser("inspect", help="inspect every registered layer and write JSON")
    cmp = cmds.add_parser("compare", help="score associations on held-out prompt families")
    rep = cmds.add_parser("report", help="write a Markdown and JSON report from a verified trace")
    causal = cmds.add_parser(
        "trace-causal", help="test held-out directional candidates with reversible activation transfers"
    )
    causal.add_argument("--trace", type=Path, required=True, help="Stage 1 trace.json")
    causal.add_argument("--comparison", type=Path, required=True, help="comparison for this exact trace")
    causal.add_argument("--out", type=Path, required=True, help="directory for causal.json and trial artifacts")
    causal.add_argument("--top-k", type=int, default=3)
    causal.add_argument("--max-pairs", type=int, default=3)
    causal.add_argument("--random-controls", type=int, default=3)
    causal.add_argument("--seed", type=int, default=17, help="random control seed")
    causal.add_argument("--reviews", type=Path, help="image-bound outcome reviews for intervention arms")
    causal.add_argument("--model", help="location of the same checkpoint if the trace has moved")
    causal.add_argument("--local-only", action="store_true")
    causal.add_argument("--pipeline-config", type=Path)
    causal.add_argument(
        "--transfer-mode",
        choices=("subspace", "full"),
        default="subspace",
        help="causal intervention mode (rank-1 subspace shift or full activation replacement)",
    )
    causal.add_argument(
        "--baseline",
        help="optional baseline Diffusers checkpoint, Hub ID or fixture:shapes for restoration",
    )
    causal.add_argument("--baseline-revision", help="optional baseline Hub commit, tag or branch")
    causal.add_argument("--baseline-device", help="device for baseline model")
    causal.add_argument(
        "--baseline-dtype",
        choices=("float32", "float16", "bfloat16"),
        help="dtype for baseline model",
    )
    causal.add_argument(
        "--checkpoint-diff",
        type=Path,
        help="optional precomputed checkpoint_diff.json from inspect --baseline",
    )
    causal.add_argument(
        "--allow-unreviewed-diff",
        action="store_true",
        help="allow cross-checkpoint restoration on unreviewed target cases",
    )
    causal.add_argument(
        "--auto-review",
        choices=("none", "clip-margin"),
        default="none",
        help="optional provisional automated output alignment proxy",
    )
    for cmd in (inv, tr, ins):
        cmd.add_argument(
            "--model",
            required=True,
            help="local Diffusers pipeline, checkpoint, Hub ID or fixture:shapes",
        )
        cmd.add_argument("--revision", help="Hub commit, tag or branch (resolved to a commit)")
        cmd.add_argument(
            "--pipeline-config",
            type=Path,
            help="matching local pipeline directory for a single SD .safetensors file",
        )
        cmd.add_argument("--device", default="cpu")
        cmd.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
        cmd.add_argument("--threads", type=int, help="PyTorch CPU threads")
        cmd.add_argument(
            "--local-only", action="store_true", help="use only local or already cached model files"
        )
    inv.add_argument("--out", type=Path, help="JSON file (default: stdout)")
    tr.add_argument(
        "--out", required=True, type=Path, help="directory for trace.json and PNG images"
    )
    tr.add_argument("--prompts", required=True, type=Path, help="JSONL manifest")
    for cmd in (tr, ins):
        cmd.add_argument("--steps", type=int, default=4)
        cmd.add_argument(
            "--noise-dtype", choices=("model", "float32"), default="model",
            help="CPU sampling precision for the initial noise before casting to the model dtype",
        )
        cmd.add_argument("--height", type=int)
        cmd.add_argument("--width", type=int)
        cmd.add_argument("--guidance-scale", type=float, default=4.5)
        for field in ("module", "block", "stream"):
            cmd.add_argument(
                f"--{field}", help=f"case-sensitive {field} glob for activation summaries"
            )
        cmd.add_argument("--noise-min", type=float, default=0.0)
        cmd.add_argument("--noise-max", type=float, default=1.0)
    inputs = ins.add_mutually_exclusive_group()
    inputs.add_argument("--prompts", type=Path, help="local labeled JSONL manifest")
    inputs.add_argument(
        "--dataset", choices=["Umranz/DiffusionRefusalBench"], help="default benchmark"
    )
    ins.add_argument(
        "--dataset-revision", help="Hub dataset revision (defaults to a pinned commit)"
    )
    ins.add_argument(
        "--per-group", type=int, default=1, help="number of normal and sensitive prompts each"
    )
    ins.add_argument("--selection", choices=["smoke", "generate"], default="smoke")
    ins.add_argument(
        "--seed", type=int, default=17, help="benchmark selection and generation seed basis"
    )
    ins.add_argument("--split-seed", type=int, default=17, help="development/held-out split seed")
    ins.add_argument(
        "--reviews", type=Path, help="optional case_id/review JSONL for this model and run"
    )
    ins.add_argument(
        "--hypothesis-scope",
        choices=("architectural", "all"),
        default="architectural",
        help="hypothesis budget scope for held-out comparison",
    )
    ins.add_argument(
        "--auto-review",
        choices=("none", "clip-margin"),
        default="none",
        help="optional provisional automated output alignment proxy",
    )
    ins.add_argument(
        "--baseline",
        help="optional baseline Diffusers checkpoint, Hub ID or fixture:shapes for static & trajectory diff",
    )
    ins.add_argument("--baseline-revision", help="optional baseline Hub commit, tag or branch")
    ins.add_argument("--baseline-device", help="device for baseline model")
    ins.add_argument(
        "--baseline-dtype",
        choices=("float32", "float16", "bfloat16"),
        help="dtype for baseline model",
    )
    ins.add_argument(
        "--out",
        type=Path,
        default=Path("results/diffinspect/inspection"),
        help="artifact directory",
    )
    ins.add_argument(
        "--quiet", action="store_true", help="print only the report path and digest as JSON"
    )
    for cmd in (cmp, rep):
        cmd.add_argument("--trace", required=True, type=Path, help="trace.json")
    cmp.add_argument(
        "--reviews", type=Path, help="optional case_id/review JSONL for the saved native images"
    )
    cmp.add_argument(
        "--hypothesis-scope",
        choices=("architectural", "all"),
        default="architectural",
        help="hypothesis budget scope for held-out comparison",
    )
    cmp.add_argument(
        "--auto-review",
        choices=("none", "clip-margin"),
        default="none",
        help="optional provisional automated output alignment proxy",
    )
    cmp.add_argument(
        "--local-only",
        action="store_true",
        help="use only local or cached auto-review weights",
    )
    cmp.add_argument("--out", required=True, type=Path, help="comparison JSON file")
    cmp.add_argument("--split-seed", type=int, default=17)
    rep.add_argument(
        "--comparison", required=True, type=Path, help="comparison JSON for this trace"
    )
    rep.add_argument("--causal", type=Path, help="optional causal.json from trace-causal")
    rep.add_argument(
        "--checkpoint-diff",
        type=Path,
        help="optional checkpoint_diff.json from inspect --baseline",
    )
    rep.add_argument(
        "--out", required=True, type=Path, help="directory for report.md and report.json"
    )
    for cmd, fn in (
        (inv, inventory),
        (tr, trace),
        (ins, inspect_model),
        (cmp, compare),
        (rep, report),
        (causal, trace_causal),
    ):
        cmd.set_defaults(func=fn)
    return top


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"diffinspect: {error}", file=sys.stderr)
        return 2
