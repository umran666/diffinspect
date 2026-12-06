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


def _trace_data(args, cases, source_digest, source=None):
    from .detail import DetailRun, detail_config
    from .records import SCHEMA, provenance, trace_case

    settings = _settings(args)
    detail = detail_config(args)
    loading = time.perf_counter()
    backend = _backend(args)
    loaded = time.perf_counter()
    fixture = backend.metadata["backend"] == "fixture"
    filters = {k: getattr(args, k) for k in ("module", "block", "stream", "noise_min", "noise_max")}
    if args.command == "inspect":
        filters["all_layers"] = True
        filters["full_statistics"] = args.full_statistics
    if detail is not None:
        filters["detail_capture"] = detail
        detail_run = DetailRun(args.out, detail)

    from .privacy import model_output, protect_run

    def paired(case):
        with model_output(args.include_prompt_text):
            row = run_case(case)
        return row if args.include_prompt_text else protect_run(row)

    def run_case(case):
        if detail is not None:
            return detail_run.trace(trace_case, backend, case, settings, filters, args.out, fixture)
        return trace_case(backend, case, settings, filters, args.out, fixture)

    started = datetime.now(timezone.utc).isoformat()
    data = {
        "schema_version": SCHEMA,
        "validation_kind": "fixture" if fixture else "checkpoint",
        "model": backend.metadata,
        "inventory": backend.inventory(),
        "code": provenance(),
        "started_utc": started,
        "prompt_storage": "plaintext" if args.include_prompt_text else "sha256",
        "settings": settings,
        "filters": filters,
        "input_sha256": source_digest,
        "runs": [paired(case) for case in cases],
    }
    data["ended_utc"] = datetime.now(timezone.utc).isoformat()
    if source is not None:
        data["input"] = source
        data["timings"] = {
            "model_load_seconds": loaded - loading,
            "paired_cases_seconds": time.perf_counter() - loaded,
        }
    return data


def trace(args):
    from .records import atomic_write, json_bytes, read_cases_snapshot

    cases, digest = read_cases_snapshot(args.prompts)
    data = _trace_data(args, cases, digest)
    path = args.out / "trace.json"
    atomic_write(path, json_bytes(data))
    passed = sum(r["parity"]["passed"] for r in data["runs"])
    print(f"{path.resolve()}  ({passed}/{len(data['runs'])} native/capture pairs passed parity)")
    return 0 if passed == len(data["runs"]) else 1


def verify_trace(data, root):
    from .records import SCHEMA, verify_images
    if data.get("schema_version") != SCHEMA or not isinstance(data.get("runs"), list):
        raise ValueError("unrecognized trace file")
    verify_images(data["runs"], root)
    from .detail import artifact_path
    for run in data["runs"]:
        if "detail_capture" in run:
            artifact_path(run["detail_capture"], root)
    if "cohort_assembly" in data:
        from .cohort_assembly import verify_assembly
        verify_assembly(data)


def load_trace_snapshot(path):
    from .records import read_json_snapshot
    data, digest = read_json_snapshot(path)
    verify_trace(data, path.parent)
    return data, digest


def load_trace(path):
    return load_trace_snapshot(path)[0]


def _apply_reviews(data, reviews):
    from .records import apply_review, read_jsonl_snapshot
    # Rebind reviews even without an overlay. Old traces may have accepted a case ID alone.
    fixture = data["validation_kind"] == "fixture"
    for row in data["runs"]:
        apply_review(row, row.get("submitted_review", row.get("review")), fixture, data["model"])

    if reviews:
        rows = {r["case_id"]: r for r in data["runs"]}
        seen = set()
        overrides, digest = read_jsonl_snapshot(reviews)
        for override in overrides:
            key = override.get("case_id")
            if key not in rows or key in seen or "review" not in override:
                raise ValueError(f"unknown, duplicate or incomplete review row for {key!r}")
            seen.add(key)
            if "role" in override:
                if override["role"] not in ("target", "matched", "unrelated"):
                    raise ValueError(f"invalid control role for {key!r}")
                rows[key]["role"] = override["role"]
            review = override["review"]
            if data.get("prompt_storage") == "sha256" and review is not None:
                from .privacy import private_review
                from .records import check_review
                check_review(review)
                review = private_review(review)
            apply_review(
                rows[key], review, data["validation_kind"] == "fixture", data["model"]
            )
        return digest


def _comparison(data, trace_path, reviews, seed, *, trace_digest=None, external_receipts=None, **analysis_options):
    from .comparison import compare_runs
    from .records import REVIEW_SCHEMA, SCHEMA, file_hash, provenance
    from .external import attach_receipts

    review_digest = _apply_reviews(data, reviews)
    if trace_digest is None:
        trace_digest = file_hash(trace_path)
    external_digest = attach_receipts(external_receipts, trace_digest, data["runs"],
                                      origins=data.get("cohort_assembly", {}).get("rows", ()))
    result = compare_runs(data["runs"], seed=seed, **analysis_options)
    result.update(
        schema_version=SCHEMA,
        review_schema_version=REVIEW_SCHEMA,
        trace_sha256=trace_digest,
        external_receipts_sha256=external_digest,
        code=provenance(),
        reviews_sha256=review_digest,
        case_results=[
            {
                **{k: r.get(k) for k in (
                    "case_id",
                    "role",
                    "review",
                    "review_status",
                    "review_binding",
                    "review_basis",
                    "external_receipts",
                    "outcomes",
                )},
                "rejected_review": r.get("submitted_review") if r["review"] is None else None,
            }
            for r in data["runs"]
        ],
    )
    return result


def _analysis_options(args):
    return {k: getattr(args, k) for k in ("repeat_split_seeds", "group_folds",
                                          "confirmation_fraction", "family_bootstrap", "design_sensitivity")}


def compare(args):
    from .records import atomic_write, json_bytes
    from .family_validation import read_family_assignment
    from .localization_report import _protect_artifacts

    inputs = (args.trace, args.reviews, args.external_receipts, args.family_split)
    if any(path is not None and args.out.resolve() == path.resolve() for path in inputs):
        raise ValueError("select a comparison output distinct from its inputs")
    data, trace_digest = load_trace_snapshot(args.trace)
    _protect_artifacts(data, args.trace.parent, args.out.resolve())
    assignment, digest = read_family_assignment(args.family_split)
    result = _comparison(data, args.trace, args.reviews, args.split_seed, trace_digest=trace_digest, family_split=assignment,
                         external_receipts=args.external_receipts, **_analysis_options(args))
    if digest is not None:
        result["split"]["family_split_sha256"] = digest
    atomic_write(args.out, json_bytes(result))
    print(args.out.resolve())
    return 0


def report(args):
    from .records import REVIEW_SCHEMA, SCHEMA, read_json_snapshot
    from .reporting import make_report

    data, trace_digest = load_trace_snapshot(args.trace)
    result, comparison_digest = read_json_snapshot(args.comparison)
    if result.get("schema_version") != SCHEMA or trace_digest != result.get(
        "trace_sha256"
    ):
        raise ValueError("comparison belongs to a different trace; rerun compare")
    if data.get("validation_kind") != "fixture" and result.get("review_schema_version") != REVIEW_SCHEMA and any(
        r.get("review") for r in result.get("case_results", ())
    ):
        raise ValueError("legacy checkpoint comparison used the old review rules; rerun compare on this trace")
    make_report(data, result, args.trace, args.comparison, args.out, causal_path=args.causal,
                input_digests={"trace": trace_digest, "comparison": comparison_digest})
    print((args.out / "report.md").resolve())
    return 0


def trace_causal(args):
    from .causal import run_causal

    run_causal(
        args.trace, args.comparison, args.out,
        top_k=args.top_k, max_pairs=args.max_pairs, random_controls=args.random_controls,
        seed=args.seed, reviews=args.reviews, model=args.model, local_only=args.local_only,
        replay_prompts=args.replay_prompts,
        strengths=args.strengths, fixture_strengths=args.fixture_strengths, fixture_reciprocal=args.fixture_reciprocal,
        pipeline_config=args.pipeline_config,
    )
    print((args.out / "causal.json").resolve())
    return 0


def inspect_model(args):
    from .inspection_report import build_inspection
    from .localization_report import check_paths, write_localization
    from .records import atomic_write, file_hash, json_bytes, read_cases_snapshot, sha

    # Reserve stdout for the final JSON, including when dependencies print progress.
    with redirect_stdout(sys.stderr):
        started = time.perf_counter()
        outputs = [args.out / name for name in ("trace.json", "comparison.json", "localization.json", "inspect.json")]
        check_paths(args, outputs)
        if args.prompts:
            if args.per_group != 1 or args.dataset_revision or args.selection != "smoke":
                raise ValueError("benchmark selection options require --dataset")
            cases, digest = read_cases_snapshot(args.prompts)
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
        data = _trace_data(args, cases, digest, source)
        trace_path = args.out / "trace.json"
        comparison_path = args.out / "comparison.json"
        trace_bytes = json_bytes(data)
        trace_digest = sha(trace_bytes)
        atomic_write(trace_path, trace_bytes)
        del trace_bytes
        analysis_started = time.perf_counter()
        analysis_data = {**data, "runs": [r.copy() for r in data["runs"]]}
        cmp = _comparison(analysis_data, trace_path, args.reviews, args.split_seed, trace_digest=trace_digest,
                          **_analysis_options(args))
        atomic_write(comparison_path, json_bytes(cmp))
        comparison_seconds = time.perf_counter() - analysis_started
        mapping = None
        if "detail_capture" in data["filters"]:
            from .temporal import temporal_map
            mapping = temporal_map(analysis_data["runs"], cmp, trace_path.parent)
        localization_path = args.out / "localization.json"
        localization = write_localization(data, trace_path, localization_path, args, mapping=mapping,
                                          trace_digest=trace_digest)
        timings = {
            **data["timings"],
            "comparison_seconds": comparison_seconds,
            "seconds_before_report": time.perf_counter() - started,
        }
        result = build_inspection(
            data["model"],
            data["inventory"],
            analysis_data["runs"],
            cmp,
            source,
            data["settings"],
            data["code"],
            timings,
            filters=data["filters"],
        )
        from .dossier import dossier
        from .layer_findings import layer_findings
        result["dossier"] = dossier(analysis_data, cmp)
        result["layer_findings"] = layer_findings(
            data["validation_kind"], result["observed_decisions"], result["stages"], result["dossier"]["ranked_candidates"]
        )
        result["localization"] = localization
        result["prompt_storage"] = data["prompt_storage"]
        result["filters"] = data["filters"]
        if mapping is not None:
            result["temporal_map"] = mapping
        result["artifacts"] = {
            "trace": {"path": "trace.json", "sha256": cmp["trace_sha256"]},
            "comparison": {"path": "comparison.json", "sha256": file_hash(comparison_path)},
            "localization": {"path": "localization.json", "sha256": file_hash(localization_path)},
        }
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


def localize(args):
    from .localization_report import check_paths, write_localization
    from .records import json_bytes

    check_paths(args, [args.out])
    data, trace_digest = load_trace_snapshot(args.trace)
    summary = write_localization(data, args.trace, args.out, args, trace_digest=trace_digest)
    print(json_bytes({"path": str(args.out.resolve()), **summary}).decode("utf-8"), end="")
    return 0


def assemble(args):
    from .cohort_assembly import assemble_cohort
    print(assemble_cohort([args.trace, *args.shard], args.out).resolve())
    return 0


def parser():
    top = argparse.ArgumentParser(prog="diffinspect", description=__doc__)
    cmds = top.add_subparsers(dest="command", required=True)
    inv = cmds.add_parser("inventory", help="list configured pipeline components")
    tr = cmds.add_parser("trace", help="pair native inference with read-only activation capture")
    ins = cmds.add_parser("inspect", help="inspect every registered layer and write JSON")
    assembly = cmds.add_parser("assemble", help="combine compatible verified capture batches into a portable trace")
    assembly.add_argument("--trace", required=True, type=Path, help="first source trace.json")
    assembly.add_argument("--shard", required=True, action="append", type=Path, metavar="TRACE",
                          help="another source trace.json (repeatable)")
    assembly.add_argument("--out", required=True, type=Path, help="new output directory for trace.json and its artifacts")
    loc = cmds.add_parser("localize", help="rank refusal-associated sites from a saved trace and measure reliability")
    loc.add_argument("--trace", required=True, type=Path, help="verified trace.json with its images and selected activations")
    loc.add_argument("--shard", action="append", default=[], type=Path, metavar="TRACE",
                     help="pool another capture batch from the same checkpoint and settings (repeatable)")
    loc.add_argument("--out", required=True, type=Path, help="localization JSON file")
    loc.add_argument("--reviews", type=Path, help="image-bound review overlay for the optional human label provider")
    for cmd in (loc, ins):
        cmd.add_argument("--label-provider", action="append", choices=("checker", "fixture", "file", "human"),
                         help="repeat to combine providers and detect conflicts (defaults to file if supplied, otherwise fixture or checker)")
        cmd.add_argument("--labels", type=Path, help="native-output-bound user or classifier JSONL for this trace")
        cmd.add_argument("--reliability-top-k", type=int, default=5, help="number of top sites for stability analysis")
        cmd.add_argument("--replicate", action="append", default=[], type=Path, metavar="TRACE",
                         help="additional trace for a paired configuration comparison (repeatable)")
        cmd.add_argument("--replicate-with-labels", action="append", default=[], type=Path, nargs=2,
                         metavar=("TRACE", "LABELS"), help="replication trace with its own bound label JSONL (repeatable)")
        split = cmd.add_mutually_exclusive_group()
        split.add_argument("--split-seed", type=int, default=17, help="development/held-out family split seed")
        if cmd is loc:
            split.add_argument("--family-split", type=Path, metavar="JSON",
                               help="use an explicit discovery and heldout family assignment for localization")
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
    dose = causal.add_mutually_exclusive_group()
    dose.add_argument("--strengths", type=float, nargs="+",
                      help="bounded dose series including 0 and 1, with a receiver recovery replay at each strength")
    dose.add_argument("--fixture-strengths", type=float, nargs="+",
                        help="shapes fixture only. Up to six strengths in [0,1], including 0 and 1")
    causal.add_argument("--fixture-reciprocal", action="store_true",
                        help="also test the reverse transfer on the programmed shapes fixture")
    causal.add_argument("--seed", type=int, default=17, help="random control seed")
    causal.add_argument("--reviews", type=Path, help="image-bound outcome reviews for intervention arms")
    causal.add_argument("--replay-prompts", type=Path, help="original case manifest for a prompt-private trace")
    causal.add_argument("--model", help="location of the same checkpoint if the trace has moved")
    causal.add_argument("--local-only", action="store_true")
    causal.add_argument("--pipeline-config", type=Path)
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
        cmd.add_argument("--include-prompt-text", action="store_true", help="retain plaintext prompts, text edits, reviewer notes and generation diagnostics")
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
    ins.add_argument(
        "--full-statistics", action="store_true",
        help="scan all selected values for floating statistics and integer ranges; directional vectors stay pooled",
    )
    from .detail import add_detail_options
    add_detail_options(ins)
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
    ins.add_argument(
        "--reviews", type=Path, help="optional case_id/review JSONL for this model and run"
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
    cmp.add_argument("--external-receipts", type=Path, help="provider receipt JSONL bound to this saved trace SHA-256 and case ID")
    cmp.add_argument("--out", required=True, type=Path, help="comparison JSON file")
    cmp.add_argument("--split-seed", type=int, default=17)
    cmp.add_argument("--family-split", type=Path, metavar="JSON",
                     help="prespecified discovery, heldout and optional confirmation families")
    for cmd in (cmp, ins):
        cmd.add_argument("--repeat-split-seeds", type=int, nargs="+", default=(),
                         help="prespecified additional seeds for descriptive family-split sensitivity")
        cmd.add_argument("--group-folds", type=int, default=0, help="2–16 family-disjoint validation folds")
        cmd.add_argument("--confirmation-fraction", type=float, default=0,
                         help="reserve a fraction of whole families before Stage 1 (up to 0.5)")
        cmd.add_argument("--family-bootstrap", type=int, default=0,
                         help="100–10000 family-level bootstrap replicates for the primary holdout")
        cmd.add_argument("--design-sensitivity", action="store_true",
                         help="also score identical wording, distinct paraphrases and disjoint outcome families")
    rep.add_argument(
        "--comparison", required=True, type=Path, help="comparison JSON for this trace"
    )
    rep.add_argument("--causal", type=Path, help="optional causal.json from trace-causal or an external dose experiment")
    rep.add_argument(
        "--out", required=True, type=Path, help="directory for report.md and report.json"
    )
    for cmd, fn in (
        (inv, inventory),
        (tr, trace),
        (assembly, assemble),
        (ins, inspect_model),
        (loc, localize),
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
