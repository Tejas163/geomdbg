from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .schema import SCHEMA_VERSION, TensorRef, TraceRecord, TraceValidationError, sanitize_tensor_key


class TraceWriter:
    """Append-only JSONL + sharded NumPy NPZ writer for a single debugger run."""

    def __init__(
        self,
        run_dir: str | Path,
        run_id: str,
        manifest: dict[str, Any],
        max_shard_bytes: int = 64 * 1024 * 1024,
        compress: bool = False,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.max_shard_bytes = max_shard_bytes
        self.compress = compress

        self.tensors_dir = self.run_dir / "tensors"
        self.tensors_dir.mkdir(parents=True, exist_ok=True)

        self._manifest_path = self.run_dir / "manifest.json"
        self._traces_path = self.run_dir / "traces.jsonl"

        manifest_payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            **manifest,
        }
        self._write_json_atomic(self._manifest_path, manifest_payload)

        self._trace_fp = self._traces_path.open("a", encoding="utf-8", buffering=1)
        self._shard_idx = self._next_shard_index()
        self._pending_arrays: dict[str, np.ndarray] = {}
        self._pending_bytes = 0
        self._closed = False

    def _next_shard_index(self) -> int:
        existing = sorted(self.tensors_dir.glob("shard_*.npz"))
        if not existing:
            return 0
        last = existing[-1].stem.split("_")[-1]
        return int(last) + 1 if last.isdigit() else len(existing)

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump(payload, fp, indent=2, sort_keys=True, allow_nan=False)
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _current_shard_rel(self) -> str:
        return f"tensors/shard_{self._shard_idx:03d}.npz"

    def write_record(
        self,
        pass_kind: str,
        prompt_id: str,
        target: str,
        capture_mode: str,
        metrics: dict[str, float] | None = None,
        tensor: np.ndarray | None = None,
        tensor_suffix: str | None = None,
        intervention_id: str | None = None,
        flags: list[str] | None = None,
    ) -> TraceRecord:
        if self._closed:
            raise RuntimeError("TraceWriter is already closed")

        tensor_ref: TensorRef | None = None
        if tensor is not None:
            arr = np.asarray(tensor)
            if not np.isfinite(arr).all():
                raise TraceValidationError(f"non-finite values in tensor for {prompt_id}/{target}")
            if self._pending_bytes + arr.nbytes > self.max_shard_bytes and self._pending_arrays:
                self.flush_shard()

            shard_rel = self._current_shard_rel()
            key = sanitize_tensor_key(pass_kind, prompt_id, target, suffix=tensor_suffix)
            if key in self._pending_arrays:
                raise TraceValidationError(f"duplicate tensor key in shard buffer: {key}")

            self._pending_arrays[key] = arr
            self._pending_bytes += arr.nbytes
            tensor_ref = TensorRef(
                shard=shard_rel,
                key=key,
                dtype=str(arr.dtype),
                shape=tuple(int(d) for d in arr.shape),
            )

        record = TraceRecord(
            run_id=self.run_id,
            pass_kind=pass_kind,
            prompt_id=prompt_id,
            target=target,
            capture_mode=capture_mode,
            metrics=metrics or {},
            intervention_id=intervention_id,
            tensor_ref=tensor_ref,
            flags=flags or [],
        )
        line = json.dumps(record.to_dict(), separators=(",", ":"), allow_nan=False)
        self._trace_fp.write(line + "\n")
        return record

    def flush_shard(self) -> str | None:
        if not self._pending_arrays:
            return None
        shard_rel = self._current_shard_rel()
        shard_path = self.run_dir / shard_rel
        fd, tmp_name = tempfile.mkstemp(dir=self.tensors_dir, prefix=".tmp_", suffix=".npz")
        os.close(fd)
        try:
            save_fn = np.savez_compressed if self.compress else np.savez
            save_fn(tmp_name, **self._pending_arrays)
            os.replace(tmp_name, shard_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        finally:
            self._pending_arrays.clear()
            self._pending_bytes = 0
            self._shard_idx += 1
        return shard_rel

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.flush_shard()
        finally:
            self._trace_fp.flush()
            self._trace_fp.close()
            self._closed = True

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
