from __future__ import annotations

from typing import Sequence

import numpy as np

from .adapters.hf_torch import HuggingFaceTorchAdapter
from .store.writer import TraceWriter
from .types import Intervention


def _norm_ratio_and_drift(
    cand: np.ndarray,
    ref: np.ndarray | None,
) -> dict[str, float]:
    c = np.asarray(cand, dtype=np.float32).reshape(-1)
    c_norm = float(np.linalg.norm(c))
    if ref is None:
        return {"l2_norm": c_norm}

    r = np.asarray(ref, dtype=np.float32).reshape(-1)
    r_norm = float(np.linalg.norm(r))
    ratio = c_norm / r_norm if r_norm > 0.0 else 0.0

    if c.shape == r.shape and c_norm > 0.0 and r_norm > 0.0:
        cos_sim = float(np.dot(c, r) / (c_norm * r_norm))
        cos_sim = max(-1.0, min(1.0, cos_sim))
        drift = 1.0 - cos_sim
    else:
        drift = 0.0

    return {
        "l2_norm": c_norm,
        "l2_norm_ratio": ratio,
        "cosine_drift_vs_ref": drift,
    }


def capture_and_write(
    adapter: HuggingFaceTorchAdapter,
    writer: TraceWriter,
    prompts: Sequence[tuple[str, str]],
    targets: Sequence[str],
    pass_kind: str = "baseline",
    mode: str = "pooled_mean",
    intervention: Intervention | None = None,
    reference_activations: dict[tuple[str, str], np.ndarray] | None = None,
    store_tensors: bool = True,
) -> None:
    """Run forward capture, compute reference ratios/drift, and persist to TraceWriter."""
    traces = adapter.capture_batch(
        prompts=prompts,
        targets=targets,
        mode=mode,
        intervention=intervention,
    )
    intervention_id = (
        (intervention.intervention_id or intervention.kind)
        if intervention is not None
        else None
    )

    for trace in traces:
        for target, act in trace.activations.items():
            ref_vec = (
                reference_activations.get((trace.prompt_id, target))
                if reference_activations is not None
                else None
            )
            metrics = _norm_ratio_and_drift(act, ref_vec)
            metrics.update({f"logit_{k}": float(v) for k, v in trace.logits_summary.items()})

            writer.write_record(
                pass_kind=pass_kind,
                prompt_id=trace.prompt_id,
                target=target,
                capture_mode=mode,
                metrics=metrics,
                tensor=act if store_tensors else None,
                tensor_suffix=intervention_id,
                intervention_id=intervention_id,
            )
