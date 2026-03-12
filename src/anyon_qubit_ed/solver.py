"""Eigenvalue solver wrapping scipy.sparse.linalg.eigsh."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh


def solve(
    H: sparse.spmatrix,
    k: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    if H.shape[0] <= 2 * k + 1:
        eigvals, eigvecs = np.linalg.eigh(H.toarray())
        idx = np.argsort(eigvals)[:k]
        return eigvals[idx], eigvecs[:, idx]

    eigvals, eigvecs = eigsh(H, k=k, which="SA")
    idx = np.argsort(eigvals)
    return eigvals[idx], eigvecs[:, idx]
