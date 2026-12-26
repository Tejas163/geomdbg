from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .schema import TensorRef, TraceRecord, TraceValidationError


class TraceReader:
    """Lazy reader for a single debugger run directory."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.manifest_path = self.run_dir / "manifest.json"
        self.traces_path = self.run_dir / "traces.jsonl"
        self._shard_cache: dict[str, Any] = {}

    def read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"missing manifest.json in {self.run_dir}")
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def iter_records(self, strict: bool = True) -> Iterator[TraceRecord]:
        if not self.traces_path.exists():
            raise FileNotFoundError(f"missing traces.jsonl in {self.run_dir}")
        with self.traces_path.open("r", encoding="utf-8") as fp:
            for line_no, raw in enumerate(fp, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    rec = TraceRecord.from_dict(data)
                except (json.JSONDecodeError, TraceValidationError) as exc:
                    if strict:
                        raise TraceValidationError(f"line {line_no}: {exc}") from exc
                    continue
                yield rec

    def load_tensor(self, ref: TensorRef) -> np.ndarray:
        shard_path = self.run_dir / ref.shard
        if not shard_path.exists():
            raise FileNotFoundError(f"missing tensor shard: {shard_path}")
        if ref.shard not in self._shard_cache:
            self._shard_cache[ref.shard] = np.load(shard_path, allow_pickle=False)
        npz = self._shard_cache[ref.shard]
        if ref.key not in npz:
            raise KeyError(f"tensor key '{ref.key}' not found in {ref.shard}")
        arr = npz[ref.key]
        if tuple(arr.shape) != ref.shape or str(arr.dtype) != ref.dtype:
            raise TraceValidationError(
                f"tensor mismatch for {ref.key}: expected {(ref.shape, ref.dtype)}, got {(arr.shape, str(arr.dtype))}"
            )
        return arr

    def close(self) -> None:
        for npz in self._shard_cache.values():
            npz.close()
        self._shard_cache.clear()

    def __enter__(self) -> TraceReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
