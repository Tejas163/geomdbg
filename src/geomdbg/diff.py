from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .store.reader import TraceReader
from .store.schema import TraceRecord


@dataclass(frozen=True)
class GateThresholds:
    max_cosine_drift: float = 0.15
    max_norm_ratio_deviation: float = 0.15
    max_task_drop: float = 0.05


@dataclass
class TargetDiff:
    pass_kind: str
    prompt_id: str
    target: str
    metric_deltas: dict[str, float]
    tensor_cosine_distance: float | None
    flags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass_kind": self.pass_kind,
            "prompt_id": self.prompt_id,
            "target": self.target,
            "metric_deltas": self.metric_deltas,
            "tensor_cosine_distance": self.tensor_cosine_distance,
            "flags": self.flags,
        }


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        raise ValueError(f"cannot compute cosine distance for shapes {va.shape} and {vb.shape}")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0 if na == nb else 1.0
    sim = max(-1.0, min(1.0, float(np.dot(va, vb) / (na * nb))))
    return 1.0 - sim


def diff_runs(
    ref_reader: TraceReader,
    cand_reader: TraceReader,
    thresholds: GateThresholds = GateThresholds(),
    compute_tensor_drift: bool = True,
) -> list[TargetDiff]:
    """Compare candidate run against reference run keyed by (pass_kind, prompt_id, target)."""
    ref_index: dict[tuple[str, str, str], TraceRecord] = {
        (r.pass_kind, r.prompt_id, r.target): r for r in ref_reader.iter_records()
    }
    diffs: list[TargetDiff] = []

    for cand in cand_reader.iter_records():
        key = (cand.pass_kind, cand.prompt_id, cand.target)
        ref = ref_index.get(key)
        if ref is None:
            continue

        all_metrics = set(ref.metrics) | set(cand.metrics)
        deltas = {
            m: float(cand.metrics.get(m, 0.0)) - float(ref.metrics.get(m, 0.0))
            for m in sorted(all_metrics)
        }

        cos_dist: float | None = None
        if compute_tensor_drift and ref.tensor_ref and cand.tensor_ref:
            arr_ref = ref_reader.load_tensor(ref.tensor_ref)
            arr_cand = cand_reader.load_tensor(cand.tensor_ref)
            if arr_ref.shape == arr_cand.shape:
                cos_dist = _cosine_distance(arr_ref, arr_cand)

        flags: list[str] = []
        drift_val = cos_dist if cos_dist is not None else cand.metrics.get("cosine_drift_vs_ref")
        if drift_val is not None and drift_val > thresholds.max_cosine_drift:
            flags.append("drift_exceeded")

        norm_ratio = cand.metrics.get("l2_norm_ratio")
        if norm_ratio is not None and abs(norm_ratio - 1.0) > thresholds.max_norm_ratio_deviation:
            flags.append("norm_shift")

        task_delta = cand.metrics.get("task_delta")
        if task_delta is not None and task_delta < -abs(thresholds.max_task_drop):
            flags.append("ablation_regression")

        diffs.append(
            TargetDiff(
                pass_kind=cand.pass_kind,
                prompt_id=cand.prompt_id,
                target=cand.target,
                metric_deltas=deltas,
                tensor_cosine_distance=cos_dist,
                flags=flags,
            )
        )

    diffs.sort(
        key=lambda d: (
            -(d.tensor_cosine_distance if d.tensor_cosine_distance is not None else -1.0),
            -len(d.flags),
        )
    )
    return diffs
