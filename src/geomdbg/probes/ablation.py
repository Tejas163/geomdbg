from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..types import Intervention, ScorableAdapter
from .subspaces import SubspaceBasis


@dataclass
class AblationResult:
    intervention_id: str
    target: str
    kind: str
    mean_score_baseline: float
    mean_score_ablated: float
    mean_score_delta: float        # ablated - baseline (negative = task drop)
    mean_activation_drift: float   # 1 - cosine_sim vs baseline pooled activations
    attribution_ratio: float       # |score_delta| / (activation_drift + eps)
    per_item_deltas: dict[str, float]
    meta: dict[str, Any]


def summarize_deltas_by_stratum(
    per_item_deltas: Mapping[str, float],
    strata_by_item: Mapping[str, str] | None = None,
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for item_id, delta in per_item_deltas.items():
        stratum = (strata_by_item or {}).get(item_id) or "unstratified"
        grouped[stratum].append(float(delta))
    return {
        stratum: {
            "n_items": len(deltas),
            "mean_score_delta": float(np.mean(deltas)),
        }
        for stratum, deltas in sorted(grouped.items())
    }


def serialize_ablation_result(
    result: AblationResult,
    strata_by_item: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "intervention_id": result.intervention_id,
        "target": result.target,
        "kind": result.kind,
        "mean_score_baseline": result.mean_score_baseline,
        "mean_score_ablated": result.mean_score_ablated,
        "mean_score_delta": result.mean_score_delta,
        "mean_activation_drift": result.mean_activation_drift,
        "attribution_ratio": result.attribution_ratio,
        "per_item_deltas": result.per_item_deltas,
        "stratum_summaries": summarize_deltas_by_stratum(
            result.per_item_deltas,
            strata_by_item,
        ),
    }


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0 if na == nb else 1.0
    sim = max(-1.0, min(1.0, float(np.dot(va, vb) / (na * nb))))
    return 1.0 - sim


def build_subspace_interventions(
    subspaces: Sequence[SubspaceBasis],
    ranks: Sequence[int] = (1, 4, 16),
    kind: str = "zero_proj",
) -> list[Intervention]:
    """Generate deterministic subspace ablation specs per target and rank."""
    interventions: list[Intervention] = []
    for sub in subspaces:
        max_r = sub.basis.shape[1]
        for r in ranks:
            if r <= 0 or r > max_r:
                continue
            sliced = sub.basis[:, :r]
            iv_id = f"{kind}_{sub.target}_r{r}".replace(".", "_")
            interventions.append(
                Intervention(
                    kind=kind,
                    target=sub.target,
                    params={"basis": sliced, "rank": r},
                    intervention_id=iv_id,
                )
            )
    return interventions


def run_ablation_sweep(
    adapter: ScorableAdapter,
    pairs: Sequence[tuple[str, str, str]],          # (item_id, prompt, completion)
    interventions: Sequence[Intervention],
    probe_targets: Sequence[str] | None = None,
    mode: str = "pooled_mean",
    eps: float = 1e-4,
) -> list[AblationResult]:
    """Score baseline vs. intervened pairs and pair score drops with activation drift."""
    if not pairs:
        return []

    prompts = [(item_id, prompt) for item_id, prompt, _ in pairs]
    base_scores = adapter.score_pairs(pairs, intervention=None)

    targets = list(probe_targets) if probe_targets is not None else sorted({iv.target for iv in interventions})
    base_traces = adapter.capture_batch(prompts=prompts, targets=targets, mode=mode, intervention=None)
    base_acts: dict[tuple[str, str], np.ndarray] = {
        (tr.prompt_id, tgt): act
        for tr in base_traces
        for tgt, act in tr.activations.items()
    }

    results: list[AblationResult] = []
    for iv in interventions:
        iv_id = iv.intervention_id or f"{iv.kind}_{iv.target}"
        abl_scores = adapter.score_pairs(pairs, intervention=iv)

        item_deltas: dict[str, float] = {}
        base_vals: list[float] = []
        abl_vals: list[float] = []
        for item_id, _, _ in pairs:
            b = float(base_scores.get(item_id, 0.0))
            a = float(abl_scores.get(item_id, 0.0))
            base_vals.append(b)
            abl_vals.append(a)
            item_deltas[item_id] = a - b

        mean_base = float(np.mean(base_vals))
        mean_abl = float(np.mean(abl_vals))
        mean_delta = float(np.mean(list(item_deltas.values())))

        # Measure activation drift at the intervened target across prompts.
        abl_traces = adapter.capture_batch(prompts=prompts, targets=[iv.target], mode=mode, intervention=iv)
        drifts: list[float] = []
        for tr in abl_traces:
            ref_vec = base_acts.get((tr.prompt_id, iv.target))
            cand_vec = tr.activations.get(iv.target)
            if ref_vec is not None and cand_vec is not None:
                drifts.append(_cosine_distance(cand_vec, ref_vec))

        mean_drift = float(np.mean(drifts)) if drifts else 0.0
        ratio = abs(mean_delta) / (mean_drift + eps)

        results.append(
            AblationResult(
                intervention_id=iv_id,
                target=iv.target,
                kind=iv.kind,
                mean_score_baseline=mean_base,
                mean_score_ablated=mean_abl,
                mean_score_delta=mean_delta,
                mean_activation_drift=mean_drift,
                attribution_ratio=ratio,
                per_item_deltas=item_deltas,
                meta={"n_items": len(pairs), "capture_mode": mode},
            )
        )

    # Highest attribution ratio first.
    results.sort(key=lambda r: (-r.attribution_ratio, r.mean_score_delta))
    return results
