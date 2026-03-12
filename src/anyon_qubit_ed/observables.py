"""Physical observables computed from many-body eigenstates."""

from __future__ import annotations

import numpy as np

from .basis import HardCoreBasis


def density_matrix(psi: np.ndarray, basis: HardCoreBasis) -> np.ndarray:
    L = basis.num_sites
    rho = np.zeros((L, L), dtype=complex)
    for col_idx, state in enumerate(basis.states):
        for i in range(L):
            if not ((state >> i) & 1):
                continue
            for j in range(L):
                if i == j:
                    rho[i, i] += abs(psi[col_idx]) ** 2
                    continue
                if (state >> j) & 1:
                    continue
                new_state = state ^ (1 << i) ^ (1 << j)
                try:
                    row_idx = basis.index(new_state)
                except KeyError:
                    continue
                rho[j, i] += psi[row_idx].conj() * psi[col_idx]
    return rho


def momentum_distribution(
    psi: np.ndarray,
    basis: HardCoreBasis,
    bc: str = "open",
) -> np.ndarray:
    L = basis.num_sites
    rho = density_matrix(psi, basis)

    if bc == "periodic":
        ks = np.array([2 * np.pi * m / L for m in range(L)])
        nk = np.zeros(L)
        for m in range(L):
            for i in range(L):
                for j in range(L):
                    nk[m] += (np.exp(1j * ks[m] * (i - j)) * rho[i, j]).real
            nk[m] /= L
    else:
        nk = np.zeros(L)
        for m in range(1, L + 1):
            k = np.pi * m / (L + 1)
            val = 0.0
            for i in range(L):
                for j in range(L):
                    val += (np.sin(k * (i + 1)) * np.sin(k * (j + 1)) * rho[i, j]).real
            nk[m - 1] = 2.0 / (L + 1) * val
    return nk


def entanglement_entropy(
    psi: np.ndarray,
    basis: HardCoreBasis,
    l: int,
) -> float:
    L = basis.num_sites
    N = basis.num_particles

    all_schmidt = []
    for nA in range(max(0, N - (L - l)), min(N, l) + 1):
        nB = N - nA
        left_states = []
        right_states = []
        for s in range(1 << l):
            if bin(s).count("1") == nA:
                left_states.append(s)
        for s in range(1 << (L - l)):
            if bin(s).count("1") == nB:
                right_states.append(s)

        if not left_states or not right_states:
            continue

        left_idx = {s: i for i, s in enumerate(left_states)}
        right_idx = {s: i for i, s in enumerate(right_states)}

        M = np.zeros((len(left_states), len(right_states)), dtype=complex)
        for basis_idx, state in enumerate(basis.states):
            left_part = state & ((1 << l) - 1)
            right_part = state >> l
            if bin(left_part).count("1") != nA:
                continue
            li = left_idx[left_part]
            ri = right_idx[right_part]
            M[li, ri] = psi[basis_idx]

        sv = np.linalg.svd(M, compute_uv=False)
        all_schmidt.extend(sv.tolist())

    p = np.array(all_schmidt) ** 2
    p = p[p > 1e-30]
    return float(-np.sum(p * np.log(p)))
