from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class Intervention:
    """Read-only in-memory modification applied during a forward pass."""

    kind: str  # "zero_proj" | "keep_proj" | "scale_layer" | "mask_experts"
    target: str
    params: dict[str, Any] = field(default_factory=dict)
    intervention_id: str | None = None


@dataclass
class ForwardTrace:
    prompt_id: str
    logits_summary: dict[str, float]
    activations: dict[str, np.ndarray]
    router_topk: dict[str, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class ScorableAdapter(Protocol):
    """Minimal protocol required by counterfactual ablation sweeps."""

    run_id: str

    def capture_batch(
        self,
        prompts: Sequence[tuple[str, str]],
        targets: Sequence[str],
        mode: str = "pooled_mean",
        intervention: Intervention | None = None,
    ) -> list[ForwardTrace]:
        ...

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str, str]],
        intervention: Intervention | None = None,
    ) -> dict[str, float]:
        ...
