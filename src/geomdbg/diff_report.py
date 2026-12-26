# src/geomdbg/diff_report.py
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Sequence

from .diff import TargetDiff


@dataclass(frozen=True)
class GateSummary:
    total_records: int
    flagged_records: int
    passed: bool
    flag_counts: dict[str, int]
    missing_in_cand: int = 0
    missing_in_ref: int = 0
    shape_mismatch: int = 0
    dtype_mismatch: int = 0


def summarize_diffs(diffs: Sequence[TargetDiff]) -> GateSummary:
    counts: dict[str, int] = {}
    flagged = 0
    for item in diffs:
        if item.flags:
            flagged += 1
            for flag in item.flags:
                counts[flag] = counts.get(flag, 0) + 1
    return GateSummary(
        total_records=len(diffs),
        flagged_records=flagged,
        passed=(flagged == 0),
        flag_counts=dict(sorted(counts.items())),
        missing_in_cand=counts.get("missing_in_cand", 0),
        missing_in_ref=counts.get("missing_in_ref", 0),
        shape_mismatch=counts.get("shape_mismatch", 0),
        dtype_mismatch=counts.get("dtype_mismatch", 0),
    )


def render_json_report(
    diffs: Sequence[TargetDiff],
    top_k: int | None = None,
    compatibility_warnings: Sequence[str] = (),
    allow_mismatch: bool = False,
) -> str:
    sliced = list(diffs[:top_k]) if top_k is not None else list(diffs)
    summary = summarize_diffs(diffs)
    flagged = [item.to_dict() for item in diffs if item.flags]
    payload = {
        "summary": {
            "total_records": summary.total_records,
            "flagged_records": summary.flagged_records,
            "passed": summary.passed and (not compatibility_warnings or allow_mismatch),
            "flag_counts": summary.flag_counts,
            "missing_in_cand": summary.missing_in_cand,
            "missing_in_ref": summary.missing_in_ref,
            "unmatched_records": summary.missing_in_cand + summary.missing_in_ref,
            "shape_mismatch": summary.shape_mismatch,
            "dtype_mismatch": summary.dtype_mismatch,
            "compatibility_warnings": list(compatibility_warnings),
            "compatibility_allowed": bool(compatibility_warnings and allow_mismatch),
        },
        "top_diffs": [d.to_dict() for d in sliced],
        "flagged_diffs": flagged,
    }
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def render_markdown_report(
    diffs: Sequence[TargetDiff],
    ref_run: str,
    cand_run: str,
    top_k: int = 20,
    compatibility_warnings: Sequence[str] = (),
    allow_mismatch: bool = False,
) -> str:
    summary = summarize_diffs(diffs)
    passed = summary.passed and (not compatibility_warnings or allow_mismatch)
    status = "PASS" if passed else "FAIL"
    lines = [
        "# geomdbg Diff Report",
        "",
        f"- **Status:** {status}",
        f"- **Reference:** `{ref_run}`",
        f"- **Candidate:** `{cand_run}`",
        f"- **Records compared:** {summary.total_records}",
        f"- **Flagged records:** {summary.flagged_records}",
        f"- **Missing in candidate:** {summary.missing_in_cand}",
        f"- **Missing in reference:** {summary.missing_in_ref}",
        f"- **Shape mismatches:** {summary.shape_mismatch}",
        f"- **Dtype mismatches:** {summary.dtype_mismatch}",
        f"- **Compatibility warnings:** {len(compatibility_warnings)}",
        f"- **Compatibility mismatches allowed:** "
        f"{'yes' if compatibility_warnings and allow_mismatch else 'no'}",
    ]
    if summary.flag_counts:
        flags_str = ", ".join(f"{k}={v}" for k, v in summary.flag_counts.items())
        lines.append(f"- **Flags:** {flags_str}")
    if compatibility_warnings:
        lines.extend(["", "## Compatibility warnings", ""])
        lines.extend(f"- {warning}" for warning in compatibility_warnings)

    lines.extend(
        [
            "",
            "| Pass | Prompt | Target | Cosine Drift | Flags |",
            "| :--- | :--- | :--- | ---: | :--- |",
        ]
    )

    for item in list(diffs)[:top_k]:
        drift = (
            f"{item.tensor_cosine_distance:.4f}"
            if item.tensor_cosine_distance is not None
            else "n/a"
        )
        flags = ", ".join(item.flags) if item.flags else "-"
        lines.append(
            f"| {item.pass_kind} | {item.prompt_id} | {item.target} | {drift} | {flags} |"
        )

    flagged = [item for item in diffs if item.flags]
    if flagged:
        lines.extend(
            [
                "",
                "## All flagged records",
                "",
                "| Pass | Prompt | Target | Flags |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for item in flagged:
            lines.append(
                f"| {item.pass_kind} | {item.prompt_id} | {item.target} | {', '.join(item.flags)} |"
            )

    return "\n".join(lines)
