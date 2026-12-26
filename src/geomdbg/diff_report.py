# src/geomdbg/diff/report.py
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
    )


def render_json_report(diffs: Sequence[TargetDiff], top_k: int | None = None) -> str:
    sliced = list(diffs[:top_k]) if top_k is not None else list(diffs)
    summary = summarize_diffs(diffs)
    payload = {
        "summary": {
            "total_records": summary.total_records,
            "flagged_records": summary.flagged_records,
            "passed": summary.passed,
            "flag_counts": summary.flag_counts,
        },
        "top_diffs": [d.to_dict() for d in sliced],
    }
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def render_markdown_report(
    diffs: Sequence[TargetDiff],
    ref_run: str,
    cand_run: str,
    top_k: int = 20,
) -> str:
    summary = summarize_diffs(diffs)
    status = "PASS" if summary.passed else "FAIL"
    lines = [
        "# geomdbg Diff Report",
        "",
        f"- **Status:** {status}",
        f"- **Reference:** `{ref_run}`",
        f"- **Candidate:** `{cand_run}`",
        f"- **Records compared:** {summary.total_records}",
        f"- **Flagged records:** {summary.flagged_records}",
    ]
    if summary.flag_counts:
        flags_str = ", ".join(f"{k}={v}" for k, v in summary.flag_counts.items())
        lines.append(f"- **Flags:** {flags_str}")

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

    return "\n".join(lines)
