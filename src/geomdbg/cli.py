from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from .adapters.hf_torch import HuggingFaceTorchAdapter
from .diff import GateThresholds, diff_runs, load_threshold_overrides
from .diff_report import render_json_report, render_markdown_report, summarize_diffs
from .probes.ablation import (
    build_subspace_interventions,
    run_ablation_sweep,
    serialize_ablation_result,
)
from .probes.subspaces import IncrementalSubspaceSketch
from .provenance import build_run_manifest, compatibility_warnings, sha256_file
from .runner import capture_and_write
from .store.reader import TraceReader
from .store.schema import SCHEMA_VERSION
from .store.writer import TraceWriter


def _load_prompts(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rows.append((str(obj["prompt_id"]), str(obj["prompt"])))
    return rows


def _load_pairs(path: Path) -> list[tuple[str, str, str]]:
    pairs, _ = _load_pairs_with_strata(path)
    return pairs


def _load_pairs_with_strata(
    path: Path,
) -> tuple[list[tuple[str, str, str]], dict[str, str]]:
    rows: list[tuple[str, str, str]] = []
    strata: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        item_id = str(obj["item_id"])
        rows.append((item_id, str(obj["prompt"]), str(obj["completion"])))
        stratum = obj.get("stratum")
        if stratum is not None:
            if not isinstance(stratum, str) or not stratum.strip():
                raise ValueError(f"stratum for item {item_id!r} must be a non-empty string")
            strata[item_id] = stratum.strip()
    return rows, strata


def _make_run_id(model_id: str, targets: list[str], mode: str, salt: str = "") -> str:
    payload = json.dumps({"model": model_id, "targets": targets, "mode": mode, "salt": salt}, sort_keys=True)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _load_hf_model_and_tokenizer(
    model_id: str,
    dtype: str,
    revision: str | None = None,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)
    load_kwargs = {"revision": revision} if revision is not None else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **load_kwargs)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto",
        **load_kwargs,
    )
    return model, tokenizer


def cmd_probe(args: argparse.Namespace) -> int:
    prompts_path = Path(args.prompts)
    prompts = _load_prompts(prompts_path)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    run_id = args.run_id or _make_run_id(args.model, targets, args.mode, salt=args.out)

    model, tokenizer = _load_hf_model_and_tokenizer(args.model, args.dtype, args.revision)
    adapter = HuggingFaceTorchAdapter(model=model, tokenizer=tokenizer, run_id=run_id, max_length=args.max_length)

    import torch

    manifest = build_run_manifest(
        model_id=args.model,
        model=model,
        tokenizer=tokenizer,
        max_length=args.max_length,
        dtype=args.dtype,
        targets=targets,
        capture_mode=args.mode,
        prompts_sha256=sha256_file(prompts_path),
        torch_version=str(torch.__version__),
        requested_revision=args.revision,
    )
    with TraceWriter(args.out, run_id=run_id, manifest=manifest) as writer:
        capture_and_write(
            adapter=adapter,
            writer=writer,
            prompts=prompts,
            targets=targets,
            pass_kind=args.pass_kind,
            mode=args.mode,
            store_tensors=not args.no_tensors,
        )
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    pairs_path = Path(args.pairs)
    pairs, strata_by_item = _load_pairs_with_strata(pairs_path)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    ranks = [int(r) for r in args.ranks.split(",") if r.strip()]
    run_id = args.run_id or _make_run_id(args.model, targets, args.mode, salt="ablate")

    model, tokenizer = _load_hf_model_and_tokenizer(args.model, args.dtype, args.revision)
    adapter = HuggingFaceTorchAdapter(model=model, tokenizer=tokenizer, run_id=run_id, max_length=args.max_length)

    prompts = [(item_id, prompt) for item_id, prompt, _ in pairs]
    traces = adapter.capture_batch(prompts=prompts, targets=targets, mode=args.mode)

    sketches = {t: IncrementalSubspaceSketch(target=t, rank=max(ranks)) for t in targets}
    for tr in traces:
        for t, vec in tr.activations.items():
            if t in sketches:
                sketches[t].update(vec)

    bases = [sk.extract() for sk in sketches.values() if sk._n > 0]
    interventions = build_subspace_interventions(bases, ranks=ranks, kind="zero_proj")
    results = run_ablation_sweep(adapter=adapter, pairs=pairs, interventions=interventions, probe_targets=targets)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import torch

    manifest = build_run_manifest(
        model_id=args.model,
        model=model,
        tokenizer=tokenizer,
        max_length=args.max_length,
        dtype=args.dtype,
        targets=targets,
        capture_mode=args.mode,
        prompts_sha256=sha256_file(pairs_path),
        torch_version=str(torch.__version__),
        requested_revision=args.revision,
    )
    payload = [serialize_ablation_result(result, strata_by_item) for result in results]
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    manifest_path = out_path.with_name(f"{out_path.stem}.manifest.json")
    manifest_path.write_text(
        json.dumps(
            {"schema_version": SCHEMA_VERSION, "run_id": run_id, **manifest},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    thresholds = GateThresholds(
        max_cosine_drift=args.max_drift,
        max_norm_ratio_deviation=args.max_norm_dev,
        max_task_drop=args.max_task_drop,
    )
    threshold_overrides = (
        load_threshold_overrides(args.thresholds_file)
        if args.thresholds_file
        else None
    )
    with TraceReader(args.ref) as r_ref, TraceReader(args.cand) as r_cand:
        ref_manifest = r_ref.read_manifest()
        cand_manifest = r_cand.read_manifest()
        run_warnings = compatibility_warnings(ref_manifest, cand_manifest)
        if run_warnings and not args.allow_mismatch:
            for warning in run_warnings:
                print(f"warning: run compatibility: {warning}", file=sys.stderr)
        diffs = diff_runs(
            r_ref,
            r_cand,
            thresholds=thresholds,
            compute_tensor_drift=not args.no_tensor_drift,
            threshold_overrides=threshold_overrides,
        )

    if args.format == "json":
        report = render_json_report(
            diffs,
            top_k=args.top_k,
            compatibility_warnings=run_warnings,
            allow_mismatch=args.allow_mismatch,
        )
    else:
        report = render_markdown_report(
            diffs,
            ref_run=args.ref,
            cand_run=args.cand,
            top_k=args.top_k,
            compatibility_warnings=run_warnings,
            allow_mismatch=args.allow_mismatch,
        )

    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    else:
        print(report)

    summary = summarize_diffs(diffs)
    compatibility_failed = bool(run_warnings and not args.allow_mismatch)
    return 0 if (not args.strict or (summary.passed and not compatibility_failed)) else 1


def cmd_ui(args: argparse.Namespace) -> int:
    if importlib.util.find_spec("streamlit") is None:
        print(
            'The UI extra is not installed. Install it with: python -m pip install "geomdbg[ui]"',
            file=sys.stderr,
        )
        return 1

    env = os.environ.copy()
    env["GEOMDBG_RUNS_DIR"] = str(Path(args.runs_dir).expanduser().resolve())
    app_path = Path(__file__).with_name("ui.py")
    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", str(app_path)],
        env=env,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="geomdbg", description="Geometric model debugger CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Capture activations and metrics into a run directory")
    p_probe.add_argument("--model", required=True)
    p_probe.add_argument("--prompts", required=True, help="JSONL with prompt_id and prompt")
    p_probe.add_argument("--targets", required=True, help="Comma-separated module names")
    p_probe.add_argument("--out", required=True, help="Output run directory")
    p_probe.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    p_probe.add_argument("--mode", default="pooled_mean", choices=["pooled_mean", "last_token", "full_seq"])
    p_probe.add_argument("--pass-kind", default="baseline", choices=["baseline", "intervention", "reference"])
    p_probe.add_argument("--max-length", type=int, default=512)
    p_probe.add_argument("--revision", default=None, help="Optional Hugging Face model/tokenizer revision")
    p_probe.add_argument("--run-id", default=None)
    p_probe.add_argument("--no-tensors", action="store_true")
    p_probe.set_defaults(func=cmd_probe)

    p_ablate = sub.add_parser("ablate", help="Run subspace PCA + counterfactual ablation sweep")
    p_ablate.add_argument("--model", required=True)
    p_ablate.add_argument("--pairs", required=True, help="JSONL with item_id, prompt, completion")
    p_ablate.add_argument("--targets", required=True)
    p_ablate.add_argument("--ranks", default="1,4,16")
    p_ablate.add_argument("--out", required=True, help="Output JSON report path")
    p_ablate.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    p_ablate.add_argument("--mode", default="pooled_mean", choices=["pooled_mean", "last_token", "full_seq"])
    p_ablate.add_argument("--max-length", type=int, default=512)
    p_ablate.add_argument("--revision", default=None, help="Optional Hugging Face model/tokenizer revision")
    p_ablate.add_argument("--run-id", default=None)
    p_ablate.set_defaults(func=cmd_ablate)

    p_diff = sub.add_parser("diff", help="Diff two trace runs and enforce gate thresholds")
    p_diff.add_argument("--ref", required=True, help="Reference run directory")
    p_diff.add_argument("--cand", required=True, help="Candidate run directory")
    p_diff.add_argument("--format", default="markdown", choices=["markdown", "json"])
    p_diff.add_argument("--top-k", type=int, default=20)
    p_diff.add_argument("--max-drift", type=float, default=0.15)
    p_diff.add_argument("--max-norm-dev", type=float, default=0.15)
    p_diff.add_argument("--max-task-drop", type=float, default=0.05)
    p_diff.add_argument("--no-tensor-drift", action="store_true")
    p_diff.add_argument("--thresholds-file", default=None, help="JSON file with per-target threshold overrides")
    p_diff.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Allow comparisons with incompatible run metadata",
    )
    p_diff.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if gate flags or unallowed compatibility mismatches are present",
    )
    p_diff.add_argument("--out", default=None)
    p_diff.set_defaults(func=cmd_diff)

    p_ui = sub.add_parser("ui", help="Launch the Streamlit trace viewer")
    p_ui.add_argument("--runs-dir", default="runs", help="Directory containing trace run directories")
    p_ui.set_defaults(func=cmd_ui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
