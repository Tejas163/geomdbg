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
from .diff import GateThresholds, diff_runs
from .diff_report import render_json_report, render_markdown_report, summarize_diffs
from .probes.ablation import build_subspace_interventions, run_ablation_sweep
from .probes.subspaces import IncrementalSubspaceSketch
from .runner import capture_and_write
from .store.reader import TraceReader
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
    rows: list[tuple[str, str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rows.append((str(obj["item_id"]), str(obj["prompt"]), str(obj["completion"])))
    return rows


def _make_run_id(model_id: str, targets: list[str], mode: str, salt: str = "") -> str:
    payload = json.dumps({"model": model_id, "targets": targets, "mode": mode, "salt": salt}, sort_keys=True)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _load_hf_model_and_tokenizer(model_id: str, dtype: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype, device_map="auto")
    return model, tokenizer


def cmd_probe(args: argparse.Namespace) -> int:
    prompts = _load_prompts(Path(args.prompts))
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    run_id = args.run_id or _make_run_id(args.model, targets, args.mode, salt=args.out)

    model, tokenizer = _load_hf_model_and_tokenizer(args.model, args.dtype)
    adapter = HuggingFaceTorchAdapter(model=model, tokenizer=tokenizer, run_id=run_id, max_length=args.max_length)

    manifest = {"model": args.model, "dtype": args.dtype, "targets": targets, "mode": args.mode}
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
    pairs = _load_pairs(Path(args.pairs))
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    ranks = [int(r) for r in args.ranks.split(",") if r.strip()]
    run_id = args.run_id or _make_run_id(args.model, targets, args.mode, salt="ablate")

    model, tokenizer = _load_hf_model_and_tokenizer(args.model, args.dtype)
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
    payload = [
        {
            "intervention_id": r.intervention_id,
            "target": r.target,
            "kind": r.kind,
            "mean_score_baseline": r.mean_score_baseline,
            "mean_score_ablated": r.mean_score_ablated,
            "mean_score_delta": r.mean_score_delta,
            "mean_activation_drift": r.mean_activation_drift,
            "attribution_ratio": r.attribution_ratio,
            "per_item_deltas": r.per_item_deltas,
        }
        for r in results
    ]
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    thresholds = GateThresholds(
        max_cosine_drift=args.max_drift,
        max_norm_ratio_deviation=args.max_norm_dev,
        max_task_drop=args.max_task_drop,
    )
    with TraceReader(args.ref) as r_ref, TraceReader(args.cand) as r_cand:
        diffs = diff_runs(
            r_ref,
            r_cand,
            thresholds=thresholds,
            compute_tensor_drift=not args.no_tensor_drift,
        )

    if args.format == "json":
        report = render_json_report(diffs, top_k=args.top_k)
    else:
        report = render_markdown_report(diffs, ref_run=args.ref, cand_run=args.cand, top_k=args.top_k)

    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    else:
        print(report)

    summary = summarize_diffs(diffs)
    return 0 if (summary.passed or not args.strict) else 1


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
    p_diff.add_argument("--strict", action="store_true", help="Exit 1 if any gate flags trigger")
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
