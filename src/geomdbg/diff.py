from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .store.reader import TraceReader
from .store.schema import TraceRecord


@dataclass(frozen=True)
class GateThresholds:
    max_cosine_drift: float = 0.15
    max_norm_ratio_deviation: float = 0.15
    max_task_drop: float = 0.05

    def __post_init__(self) -> None:
        for field_name in ("max_cosine_drift", "max_norm_ratio_deviation", "max_task_drop"):
            value = getattr(self, field_name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field_name} must be finite and non-negative")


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


_THRESHOLD_FIELDS = frozenset(
    {"max_cosine_drift", "max_norm_ratio_deviation", "max_task_drop"}
)


def _validate_threshold_overrides(
    overrides: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    if not isinstance(overrides, Mapping):
        raise ValueError("threshold overrides must be an object keyed by target name")
    normalized: dict[str, dict[str, float]] = {}
    for target, values in overrides.items():
        if not isinstance(target, str) or not target:
            raise ValueError("threshold override targets must be non-empty strings")
        if not isinstance(values, Mapping):
            raise ValueError(f"threshold overrides for {target!r} must be an object")
        unknown = set(values) - _THRESHOLD_FIELDS
        if unknown:
            raise ValueError(f"unknown threshold fields for {target!r}: {sorted(unknown)}")
        normalized[target] = {}
        for name, value in values.items():
            if isinstance(value, bool):
                raise ValueError(f"{name} for {target!r} must be a non-negative number")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} for {target!r} must be a non-negative number") from exc
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"{name} for {target!r} must be finite and non-negative")
            normalized[target][name] = number
    return normalized


def load_threshold_overrides(path: str | Path) -> dict[str, dict[str, float]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("thresholds file must contain an object keyed by target name")
    return _validate_threshold_overrides(data)


def diff_runs(
    ref_reader: TraceReader,
    cand_reader: TraceReader,
    thresholds: GateThresholds = GateThresholds(),
    compute_tensor_drift: bool = True,
    threshold_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[TargetDiff]:
    """Compare candidate run against reference run keyed by (pass_kind, prompt_id, target)."""
    ref_index: dict[tuple[str, str, str], TraceRecord] = {
        (r.pass_kind, r.prompt_id, r.target): r for r in ref_reader.iter_records()
    }
    cand_index: dict[tuple[str, str, str], TraceRecord] = {
        (r.pass_kind, r.prompt_id, r.target): r for r in cand_reader.iter_records()
    }
    overrides = _validate_threshold_overrides(threshold_overrides or {})
    diffs: list[TargetDiff] = []

    for key in sorted(set(ref_index) | set(cand_index)):
        ref = ref_index.get(key)
        cand = cand_index.get(key)
        if cand is None:
            diffs.append(
                TargetDiff(
                    pass_kind=key[0],
                    prompt_id=key[1],
                    target=key[2],
                    metric_deltas={},
                    tensor_cosine_distance=None,
                    flags=["missing_in_cand"],
                )
            )
            continue
        if ref is None:
            diffs.append(
                TargetDiff(
                    pass_kind=key[0],
                    prompt_id=key[1],
                    target=key[2],
                    metric_deltas={},
                    tensor_cosine_distance=None,
                    flags=["missing_in_ref"],
                )
            )
            continue

        all_metrics = set(ref.metrics) | set(cand.metrics)
        deltas = {
            m: float(cand.metrics.get(m, 0.0)) - float(ref.metrics.get(m, 0.0))
            for m in sorted(all_metrics)
        }

        cos_dist: float | None = None
        flags: list[str] = []
        if ref.tensor_ref and cand.tensor_ref:
            if ref.tensor_ref.shape != cand.tensor_ref.shape:
                flags.append("shape_mismatch")
            elif compute_tensor_drift:
                arr_ref = ref_reader.load_tensor(ref.tensor_ref)
                arr_cand = cand_reader.load_tensor(cand.tensor_ref)
                if arr_ref.shape == arr_cand.shape:
                    cos_dist = _cosine_distance(arr_ref, arr_cand)
                else:
                    flags.append("shape_mismatch")
            if ref.tensor_ref.dtype != cand.tensor_ref.dtype:
                flags.append("dtype_mismatch")

        target_thresholds = overrides.get(cand.target, {})
        max_cosine_drift = target_thresholds.get(
            "max_cosine_drift", thresholds.max_cosine_drift
        )
        max_norm_deviation = target_thresholds.get(
            "max_norm_ratio_deviation", thresholds.max_norm_ratio_deviation
        )
        max_task_drop = target_thresholds.get("max_task_drop", thresholds.max_task_drop)

        drift_val = cos_dist if cos_dist is not None else cand.metrics.get("cosine_drift_vs_ref")
        if drift_val is not None and drift_val > max_cosine_drift:
            flags.append("drift_exceeded")

        norm_ratio = cand.metrics.get("l2_norm_ratio")
        if norm_ratio is not None and abs(norm_ratio - 1.0) > max_norm_deviation:
            flags.append("norm_shift")

        task_delta = cand.metrics.get("task_delta")
        if task_delta is not None and task_delta < -abs(max_task_drop):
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
