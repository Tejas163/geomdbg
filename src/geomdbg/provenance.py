from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import __version__


_COMPATIBILITY_FIELDS = ("capture_mode", "padding_side", "max_length", "prompts_sha256")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cached_snapshot_revision(model_id: str, requested_revision: str | None) -> str | None:
    if Path(model_id).exists():
        return requested_revision

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        snapshot_path = snapshot_download(
            repo_id=model_id,
            revision=requested_revision,
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        return requested_revision
    return Path(snapshot_path).name


def build_run_manifest(
    *,
    model_id: str,
    model: Any,
    tokenizer: Any,
    max_length: int,
    dtype: str,
    targets: Sequence[str],
    capture_mode: str,
    prompts_sha256: str,
    torch_version: str | None,
    requested_revision: str | None = None,
) -> dict[str, Any]:
    config = getattr(model, "config", None)
    tokenizer_kwargs = getattr(tokenizer, "init_kwargs", {})
    if not isinstance(tokenizer_kwargs, Mapping):
        tokenizer_kwargs = {}
    revision = (
        getattr(config, "_commit_hash", None)
        or tokenizer_kwargs.get("_commit_hash")
        or requested_revision
    )
    if revision is None:
        revision = _cached_snapshot_revision(model_id, requested_revision)
    tokenizer_name = getattr(tokenizer, "name_or_path", None) or model_id
    padding_side = getattr(tokenizer, "padding_side", None)

    return {
        "model_id": model_id,
        "model_revision": str(revision) if revision is not None else None,
        "tokenizer_name_or_path": str(tokenizer_name),
        "padding_side": str(padding_side) if padding_side is not None else None,
        "max_length": int(max_length),
        "dtype": dtype,
        "targets": list(targets),
        "capture_mode": capture_mode,
        "prompts_sha256": prompts_sha256,
        "geomdbg_version": __version__,
        "torch_version": torch_version,
        "model": model_id,
        "mode": capture_mode,
    }


def compatibility_warnings(
    ref_manifest: Mapping[str, Any],
    cand_manifest: Mapping[str, Any],
) -> list[str]:
    warnings: list[str] = []
    for field in _COMPATIBILITY_FIELDS:
        ref_value = ref_manifest.get(field)
        cand_value = cand_manifest.get(field)
        if field == "capture_mode":
            ref_value = ref_value if ref_value is not None else ref_manifest.get("mode")
            cand_value = cand_value if cand_value is not None else cand_manifest.get("mode")
        if ref_value != cand_value and (ref_value is not None or cand_value is not None):
            warnings.append(
                f"{field} differs (reference={ref_value!r}, candidate={cand_value!r})"
            )
    return warnings
