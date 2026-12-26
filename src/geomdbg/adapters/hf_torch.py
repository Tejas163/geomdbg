from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from ..types import ForwardTrace, Intervention


@dataclass(frozen=True)
class AdapterCapabilities:
    supports_forward_hooks: bool = True
    supports_intervention: bool = True
    supports_router_weights: bool = True
    supports_logits: bool = True


class _HookScope:
    """Context manager guaranteeing PyTorch hook removal on exit or error."""

    def __init__(self) -> None:
        self._handles: list[RemovableHandle] = []

    def add(self, handle: RemovableHandle) -> None:
        self._handles.append(handle)

    def __enter__(self) -> _HookScope:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        while self._handles:
            handle = self._handles.pop()
            handle.remove()


def orthonormalize_basis(
    basis: np.ndarray | torch.Tensor,
    device: torch.device | str = "cpu",
    tol: float = 1e-5,
) -> torch.Tensor:
    """Return an orthonormal float32 basis matrix U of shape [hidden, rank]."""
    u = torch.as_tensor(basis, device=device, dtype=torch.float32)
    if u.ndim == 1:
        u = u.unsqueeze(-1)
    if u.ndim != 2 or u.shape[0] == 0 or u.shape[1] == 0:
        raise ValueError(f"Expected 2D (or 1D) non-empty basis, got shape {tuple(u.shape)}")

    col_norms = torch.linalg.vector_norm(u, dim=0)
    keep_cols = col_norms > tol
    if not torch.any(keep_cols):
        raise ValueError("Basis contains only zero/degenerate vectors")
    u = u[:, keep_cols]

    q, r = torch.linalg.qr(u, mode="reduced")
    diag = torch.abs(torch.diag(r))
    effective_rank = int((diag > tol).sum().item())
    if effective_rank == 0:
        raise ValueError("Basis is rank-deficient below tolerance")
    return q[:, :effective_rank].contiguous()


def _extract_tensor(output: Any) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    return None


def _replace_tensor(output: Any, new_tensor: torch.Tensor) -> Any:
    if isinstance(output, torch.Tensor):
        return new_tensor
    if isinstance(output, tuple):
        return (new_tensor, *output[1:])
    if isinstance(output, list):
        return [new_tensor, *output[1:]]
    return output


def _last_valid_indices(attention_mask: torch.Tensor, padding_side: str) -> torch.Tensor:
    batch_size, seq_len = attention_mask.shape
    device = attention_mask.device
    if padding_side == "left":
        return torch.full((batch_size,), seq_len - 1, device=device, dtype=torch.long)

    positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
    masked_pos = torch.where(attention_mask > 0, positions, -1)
    return masked_pos.max(dim=1).values.clamp(min=0)


def _pool_activation(
    tensor: torch.Tensor,
    mode: str,
    attention_mask: torch.Tensor | None = None,
    padding_side: str = "right",
) -> np.ndarray:
    x = tensor.detach().to(dtype=torch.float32)
    if x.ndim == 2:
        return x.cpu().numpy()
    if mode == "last_token":
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[:2] == x.shape[:2]:
            idx = _last_valid_indices(attention_mask, padding_side=padding_side)
            batch_idx = torch.arange(x.shape[0], device=x.device)
            pooled = x[batch_idx, idx]
        else:
            pooled = x[:, -1, :]
        return pooled.cpu().numpy()
    if mode == "pooled_mean":
        if attention_mask is not None and attention_mask.shape[:2] == x.shape[:2]:
            mask = attention_mask.to(dtype=x.dtype, device=x.device).unsqueeze(-1)
            denom = mask.sum(dim=1).clamp(min=1.0)
            pooled = (x * mask).sum(dim=1) / denom
        else:
            pooled = x.mean(dim=1)
        return pooled.cpu().numpy()
    if mode == "full_seq":
        return x.cpu().numpy()
    raise ValueError(f"Unsupported capture mode for HuggingFaceTorchAdapter: {mode}")


def _summarize_logits(logits: torch.Tensor, eos_token_id: int | None = None) -> dict[str, float]:
    last = logits[:, -1, :].detach().to(dtype=torch.float32)
    probs = torch.softmax(last, dim=-1)
    top2 = torch.topk(last, k=min(2, last.shape[-1]), dim=-1).values
    margin = float((top2[:, 0] - top2[:, -1]).mean().item()) if top2.shape[-1] > 1 else 0.0
    entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean().item())
    summary = {"top1_margin": margin, "entropy": entropy}
    if eos_token_id is not None and 0 <= eos_token_id < probs.shape[-1]:
        summary["eos_prob"] = float(probs[:, eos_token_id].mean().item())
    return summary


class HuggingFaceTorchAdapter:
    """ModelAdapter for HuggingFace causal LMs with scoped hooks & subspace interventions."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        run_id: str,
        device: str | torch.device | None = None,
        max_length: int = 512,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.run_id = run_id
        self.max_length = max_length
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.capabilities = AdapterCapabilities()
        self._modules: dict[str, nn.Module] = dict(model.named_modules())

    def list_targets(self) -> list[str]:
        return [name for name, mod in self._modules.items() if name and not isinstance(mod, nn.ModuleList)]

    def _resolve_module(self, target: str) -> nn.Module:
        mod = self._modules.get(target)
        if mod is None:
            raise KeyError(f"Unknown target module: {target}")
        return mod

    def _build_intervention_hook(self, intervention: Intervention):
        kind = intervention.kind
        params = intervention.params
        cached_basis: torch.Tensor | None = None

        if kind in ("zero_proj", "keep_proj"):
            raw_basis = params.get("basis")
            if raw_basis is None:
                raise ValueError(f"{kind} requires 'basis' in intervention.params")
            tol = float(params.get("ortho_tol", 1e-5))
            cached_basis = orthonormalize_basis(raw_basis, device=self.device, tol=tol)

        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            tensor = _extract_tensor(output)
            if tensor is None:
                return output

            orig_dtype = tensor.dtype
            work = tensor.to(dtype=torch.float32)

            if kind in ("zero_proj", "keep_proj"):
                assert cached_basis is not None
                u = cached_basis.to(device=work.device, dtype=torch.float32)
                if u.shape[0] != work.shape[-1]:
                    raise ValueError(
                        f"Basis hidden dim {u.shape[0]} does not match activation dim {work.shape[-1]}"
                    )
                coeffs = torch.matmul(work, u)
                proj = torch.matmul(coeffs, u.transpose(-1, -2))
                patched = (work - proj) if kind == "zero_proj" else proj
                return _replace_tensor(output, patched.to(dtype=orig_dtype))

            if kind == "scale_layer":
                scale = float(params.get("scale", 1.0))
                if not math.isfinite(scale):
                    raise ValueError(f"Non-finite scale factor: {scale}")
                return _replace_tensor(output, (work * scale).to(dtype=orig_dtype))

            if kind == "mask_experts":
                expert_indices = params.get("expert_indices", [])
                if isinstance(output, tuple) and len(output) >= 2 and isinstance(output[1], torch.Tensor):
                    router = output[1].clone()
                    for idx in expert_indices:
                        router[..., int(idx)] = float("-inf")
                    return (output[0], router, *output[2:])
                return output

            raise ValueError(f"Unsupported intervention kind: {kind}")

        return hook

    def capture_batch(
        self,
        prompts: Sequence[tuple[str, str]],
        targets: Sequence[str],
        mode: str = "pooled_mean",
        intervention: Intervention | None = None,
    ) -> list[ForwardTrace]:
        if not prompts:
            return []

        prompt_ids = [pid for pid, _ in prompts]
        texts = [txt for _, txt in prompts]
        padding_side = str(getattr(self.tokenizer, "padding_side", "right"))

        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        captured: dict[str, torch.Tensor] = {}
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        was_training = self.model.training
        self.model.eval()

        try:
            with _HookScope() as scope:
                if intervention is not None:
                    iv_mod = self._resolve_module(intervention.target)
                    scope.add(iv_mod.register_forward_hook(self._build_intervention_hook(intervention)))

                for target in targets:
                    mod = self._resolve_module(target)

                    def make_capture_hook(name: str):
                        def _cap(_m: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
                            t = _extract_tensor(out)
                            if t is not None:
                                captured[name] = t.detach().clone()
                        return _cap

                    scope.add(mod.register_forward_hook(make_capture_hook(target)))

                with torch.inference_mode():
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        finally:
            if was_training:
                self.model.train()

        logits = getattr(outputs, "logits", None)
        batch_size = input_ids.shape[0]
        traces: list[ForwardTrace] = []

        for i in range(batch_size):
            row_mask = attention_mask[i : i + 1] if attention_mask is not None else None
            row_logits = logits[i : i + 1] if logits is not None else None
            summary = _summarize_logits(row_logits, eos_token_id=eos_id) if row_logits is not None else {}

            acts: dict[str, np.ndarray] = {}
            for target, tensor in captured.items():
                row_tensor = tensor[i : i + 1]
                pooled = _pool_activation(
                    row_tensor,
                    mode=mode,
                    attention_mask=row_mask,
                    padding_side=padding_side,
                )
                acts[target] = pooled[0]

            traces.append(
                ForwardTrace(
                    prompt_id=prompt_ids[i],
                    logits_summary=summary,
                    activations=acts,
                    meta={
                        "run_id": self.run_id,
                        "capture_mode": mode,
                        "padding_side": padding_side,
                        "intervention_id": intervention.intervention_id if intervention else None,
                        "intervention_kind": intervention.kind if intervention else None,
                    },
                )
            )

        return traces

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str, str]],
        intervention: Intervention | None = None,
    ) -> dict[str, float]:
        """Mean completion log-probability per item_id under optional intervention."""
        scores: dict[str, float] = {}
        was_training = self.model.training
        self.model.eval()

        try:
            with _HookScope() as scope:
                if intervention is not None:
                    iv_mod = self._resolve_module(intervention.target)
                    scope.add(iv_mod.register_forward_hook(self._build_intervention_hook(intervention)))

                with torch.inference_mode():
                    for item_id, prompt, completion in pairs:
                        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
                        full_ids = self.tokenizer(prompt + completion, return_tensors="pt").input_ids.to(self.device)
                        prompt_len = prompt_ids.shape[1]
                        if full_ids.shape[1] <= prompt_len:
                            scores[item_id] = 0.0
                            continue

                        logits = self.model(input_ids=full_ids).logits.to(dtype=torch.float32)
                        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
                        target_tokens = full_ids[:, 1:]
                        comp_lp = (
                            log_probs[:, prompt_len - 1 :, :]
                            .gather(-1, target_tokens[:, prompt_len - 1 :, None])
                            .squeeze(-1)
                        )
                        scores[item_id] = float(comp_lp.mean().item())
        finally:
            if was_training:
                self.model.train()

        return scores
