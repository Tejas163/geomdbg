from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class SubspaceBasis:
    """Orthonormal basis U of shape [hidden_dim, rank] with explained variance."""

    target: str
    basis: np.ndarray            # float32, shape [d, k]
    singular_values: np.ndarray  # float32, shape [k]
    mean: np.ndarray             # float32, shape [d] (zeros if uncentered)
    centered: bool
    n_samples: int


class IncrementalSubspaceSketch:
    """Streaming PCA/SVD sketch using float64 second-moment accumulation."""

    def __init__(self, target: str, rank: int, centered: bool = True) -> None:
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        self.target = target
        self.rank = int(rank)
        self.centered = centered

        self._dim: int | None = None
        self._n: int = 0
        self._mean: np.ndarray | None = None
        self._gram: np.ndarray | None = None  # E[x x^T] (centered if centered=True)

    def update(self, batch: np.ndarray) -> None:
        """Ingest an activation array of shape [n, d] or [d]."""
        arr = np.asarray(batch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] == 0:
            return

        n_add, dim = arr.shape
        if self._dim is None:
            self._dim = dim
            self._mean = np.zeros(dim, dtype=np.float64)
            self._gram = np.zeros((dim, dim), dtype=np.float64)
        elif dim != self._dim:
            raise ValueError(f"Dimension mismatch for {self.target}: expected {self._dim}, got {dim}")

        if not self.centered:
            # Parallel second-moment update: G_new = (n*G_old + X^T X) / (n + n_add)
            n_total = self._n + n_add
            self._gram = (self._gram * self._n + arr.T @ arr) / n_total
            self._n = n_total
            return

        # Chan / Welford-style parallel covariance update for centered PCA.
        assert self._mean is not None and self._gram is not None
        batch_mean = arr.mean(axis=0)
        batch_centered = arr - batch_mean
        batch_cov = (batch_centered.T @ batch_centered) / n_add

        if self._n == 0:
            self._gram = batch_cov
            self._mean = batch_mean
            self._n = n_add
            return

        n_a = self._n
        n_b = n_add
        n_total = n_a + n_b
        delta = batch_mean - self._mean
        mean_term = (n_a * n_b / (n_total * n_total)) * np.outer(delta, delta)

        self._gram = (n_a / n_total) * self._gram + (n_b / n_total) * batch_cov + mean_term
        self._mean = self._mean + delta * (n_b / n_total)
        self._n = n_total

    def update_many(self, batches: Iterable[np.ndarray]) -> None:
        for batch in batches:
            self.update(batch)

    def extract(self) -> SubspaceBasis:
        """Compute top-k orthonormal singular vectors via symmetric eigendecomposition."""
        if self._dim is None or self._gram is None or self._n == 0:
            raise ValueError(f"No samples ingested for target {self.target}")

        sym = 0.5 * (self._gram + self._gram.T)
        eigvals, eigvecs = np.linalg.eigh(sym)

        # Sort descending by eigenvalue; clamp tiny numerical negatives.
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        k = min(self.rank, eigvecs.shape[1])
        basis = eigvecs[:, :k].astype(np.float32)
        svals = np.sqrt(eigvals[:k]).astype(np.float32)
        mean_out = (self._mean if self._mean is not None else np.zeros(self._dim)).astype(np.float32)

        return SubspaceBasis(
            target=self.target,
            basis=basis,
            singular_values=svals,
            mean=mean_out,
            centered=self.centered,
            n_samples=self._n,
        )


def _orthonormal_cols(mat: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    u = np.asarray(mat, dtype=np.float64)
    if u.ndim == 1:
        u = u[:, None]
    q, r = np.linalg.qr(u, mode="reduced")
    keep = np.abs(np.diag(r)) > tol
    if not np.any(keep):
        raise ValueError("Basis matrix is rank-deficient")
    return q[:, keep]


def principal_angles_deg(basis_a: np.ndarray, basis_b: np.ndarray) -> np.ndarray:
    """Return principal angles in degrees between two subspaces (ascending)."""
    qa = _orthonormal_cols(basis_a)
    qb = _orthonormal_cols(basis_b)
    # Singular values of Q_A^T Q_B equal cos(theta_i).
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    s_clamped = np.clip(s, 0.0, 1.0)
    angles_rad = np.arccos(s_clamped)
    # Largest angle first corresponds to worst subspace drift.
    return np.degrees(np.sort(angles_rad)[::-1]).astype(np.float32)


def subspace_drift(basis_a: np.ndarray, basis_b: np.ndarray) -> dict[str, float]:
    """Summarize subspace divergence via Grassmann chordal and max-angle metrics."""
    angles_deg = principal_angles_deg(basis_a, basis_b)
    angles_rad = np.radians(angles_deg)
    # Normalized chordal distance: sqrt(sum sin^2(theta_i)) / sqrt(k) in [0, 1].
    chordal_norm = float(np.sqrt(np.sum(np.sin(angles_rad) ** 2)) / max(1.0, np.sqrt(len(angles_rad))))
    return {
        "max_principal_angle_deg": float(angles_deg[0]),
        "mean_principal_angle_deg": float(np.mean(angles_deg)),
        "chordal_drift_norm": chordal_norm,
    }
