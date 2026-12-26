from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0.0"
ALLOWED_PASS_KINDS = frozenset({"baseline", "intervention", "reference"})
ALLOWED_CAPTURE_MODES = frozenset({"none", "pooled_mean", "last_token", "top_k_pca", "full_seq"})
_KEY_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_-]+")


class TraceValidationError(ValueError):
    """Raised when a manifest, trace record, or tensor reference fails validation."""


def sanitize_tensor_key(pass_kind: str, prompt_id: str, target: str, suffix: str | None = None) -> str:
    clean_target = _KEY_SANITIZE_RE.sub("_", target).strip("_")
    clean_prompt = _KEY_SANITIZE_RE.sub("_", prompt_id).strip("_")
    base = f"{pass_kind}/{clean_prompt}/{clean_target}"
    if suffix:
        clean_suffix = _KEY_SANITIZE_RE.sub("_", suffix).strip("_")
        return f"{base}__{clean_suffix}"
    return base


@dataclass(frozen=True)
class TensorRef:
    shard: str
    key: str
    dtype: str
    shape: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard": self.shard,
            "key": self.key,
            "dtype": self.dtype,
            "shape": list(self.shape),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TensorRef:
        if not isinstance(data, dict):
            raise TraceValidationError("tensor_ref must be an object")
        for req in ("shard", "key", "dtype", "shape"):
            if req not in data:
                raise TraceValidationError(f"tensor_ref missing required field: {req}")
        shape_raw = data["shape"]
        if not isinstance(shape_raw, list) or not all(isinstance(d, int) and d >= 0 for d in shape_raw):
            raise TraceValidationError("tensor_ref.shape must be a list of non-negative ints")
        return cls(
            shard=str(data["shard"]),
            key=str(data["key"]),
            dtype=str(data["dtype"]),
            shape=tuple(shape_raw),
        )


@dataclass
class TraceRecord:
    run_id: str
    pass_kind: str
    prompt_id: str
    target: str
    capture_mode: str
    metrics: dict[str, float] = field(default_factory=dict)
    intervention_id: str | None = None
    tensor_ref: TensorRef | None = None
    flags: list[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if not self.run_id:
            raise TraceValidationError("run_id is required")
        if self.pass_kind not in ALLOWED_PASS_KINDS:
            raise TraceValidationError(f"invalid pass_kind: {self.pass_kind}")
        if self.capture_mode not in ALLOWED_CAPTURE_MODES:
            raise TraceValidationError(f"invalid capture_mode: {self.capture_mode}")
        if not self.prompt_id or not self.target:
            raise TraceValidationError("prompt_id and target are required")
        for k, v in self.metrics.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                raise TraceValidationError(f"metric '{k}' must be finite numeric, got {v!r}")
        if self.tensor_ref is not None:
            TensorRef.from_dict(self.tensor_ref.to_dict())

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "pass_kind": self.pass_kind,
            "prompt_id": self.prompt_id,
            "target": self.target,
            "capture_mode": self.capture_mode,
            "intervention_id": self.intervention_id,
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "tensor_ref": self.tensor_ref.to_dict() if self.tensor_ref else None,
            "flags": list(self.flags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TraceRecord:
        if not isinstance(data, dict):
            raise TraceValidationError("trace line must be a JSON object")
        for field_name in ("run_id", "pass_kind", "prompt_id", "target", "capture_mode"):
            if field_name not in data:
                raise TraceValidationError(f"missing required trace field: {field_name}")
        tensor_ref = None
        if data.get("tensor_ref") is not None:
            tensor_ref = TensorRef.from_dict(data["tensor_ref"])
        metrics_raw = data.get("metrics") or {}
        if not isinstance(metrics_raw, dict):
            raise TraceValidationError("metrics must be an object")
        rec = cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            run_id=str(data["run_id"]),
            pass_kind=str(data["pass_kind"]),
            prompt_id=str(data["prompt_id"]),
            target=str(data["target"]),
            capture_mode=str(data["capture_mode"]),
            intervention_id=data.get("intervention_id"),
            metrics={str(k): float(v) for k, v in metrics_raw.items()},
            tensor_ref=tensor_ref,
            flags=[str(f) for f in (data.get("flags") or [])],
        )
        rec.validate()
        return rec
