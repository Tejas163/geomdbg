from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

from geomdbg.store.reader import TraceReader


def _find_runs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    runs = [path for path in root.iterdir() if path.is_dir() and (path / "manifest.json").is_file()]
    if (root / "manifest.json").is_file():
        runs.insert(0, root)
    return sorted(runs, key=lambda path: path.name.lower())


def _find_diff_reports(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(root.glob("*diff*.json"), key=lambda path: path.name.lower())


def main() -> None:
    st.set_page_config(page_title="geomdbg trace viewer", layout="wide")
    st.title("geomdbg trace viewer")

    runs_root = Path(os.environ.get("GEOMDBG_RUNS_DIR", "runs")).expanduser()
    runs = _find_runs(runs_root)
    diff_reports = _find_diff_reports(runs_root)

    run_tab, diff_tab = st.tabs(["Trace runs", "Diff reports"])
    with run_tab:
        if not runs:
            st.info(f"No trace runs with manifest.json found in {runs_root.resolve()}")
        else:
            selected_run = st.selectbox("Run", runs, format_func=lambda path: str(path))
            with TraceReader(selected_run) as reader:
                manifest = reader.read_manifest()
                records = list(reader.iter_records())

                st.subheader("Run manifest")
                st.json(manifest)
                if not records:
                    st.info("This run contains no trace records.")
                else:
                    selected_index = st.selectbox(
                        "Trace record",
                        range(len(records)),
                        format_func=lambda index: (
                            f"{records[index].pass_kind} · {records[index].prompt_id} · {records[index].target}"
                        ),
                    )
                    record = records[selected_index]

                    st.subheader("Metrics")
                    st.json(record.metrics)
                    if record.tensor_ref is not None:
                        tensor = reader.load_tensor(record.tensor_ref)
                        st.caption(f"Activation shape: {tensor.shape} · dtype: {tensor.dtype}")
                        st.line_chart(tensor.reshape(-1)[:2048])

    with diff_tab:
        if not diff_reports:
            st.info(f"No *diff*.json reports found in {runs_root.resolve()}")
        else:
            selected_report = st.selectbox(
                "Diff report",
                diff_reports,
                format_func=lambda path: path.name,
            )
            report = json.loads(selected_report.read_text(encoding="utf-8"))
            summary = report["summary"]
            status, records_count, flagged_count = st.columns(3)
            status.metric("Gate", "PASS" if summary["passed"] else "FAIL")
            records_count.metric("Compared records", summary["total_records"])
            flagged_count.metric("Flagged records", summary["flagged_records"])
            st.subheader("Flag counts")
            st.json(summary["flag_counts"])
            st.subheader("Largest differences")
            st.dataframe(report["top_diffs"])


main()
