"""Sparse Hamiltonian construction for hard-core bosons on a 1D chain."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .basis import HardCoreBasis


def build_hopping_hamiltonian(
    basis: HardCoreBasis,
    t: float = 1.0,
    phase: float = 0.0,
    hop_range: int = 1,
    bc: str = "open",
) -> sparse.spmatrix:
    L = basis.num_sites
    dim = len(basis)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[complex] = []

    for col_idx, state in enumerate(basis.states):
        for j in range(L):
            target = (j + hop_range) % L
            if bc == "open" and j + hop_range >= L:
                continue

            src_bit = (state >> j) & 1
            tgt_bit = (state >> target) & 1

            if src_bit == 1 and tgt_bit == 0:
                new_state = state ^ (1 << j) ^ (1 << target)
                row_idx = basis.index(new_state)
                rows.append(row_idx)
                cols.append(col_idx)
                vals.append(-t * np.exp(-1j * phase))

            if src_bit == 0 and tgt_bit == 1:
                new_state = state ^ (1 << j) ^ (1 << target)
                row_idx = basis.index(new_state)
                rows.append(row_idx)
                cols.append(col_idx)
                vals.append(-t * np.exp(1j * phase))

    H = sparse.coo_matrix((vals, (rows, cols)), shape=(dim, dim))
    return H.tocsr()


def build_anyon_hamiltonian(
    basis: HardCoreBasis,
    t1: float = 1.0,
    t2: float = 0.0,
    theta: float = 0.0,
    bc: str = "open",
) -> sparse.spmatrix:
    L = basis.num_sites
    dim = len(basis)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[complex] = []

    for col_idx, state in enumerate(basis.states):
        for j in range(L):
            nn_target = (j + 1) % L
            if bc == "open" and j + 1 >= L:
                pass
            else:
                src_bit = (state >> j) & 1
                tgt_bit = (state >> nn_target) & 1
                if src_bit == 1 and tgt_bit == 0:
                    new_state = state ^ (1 << j) ^ (1 << nn_target)
                    row_idx = basis.index(new_state)
                    rows.append(row_idx)
                    cols.append(col_idx)
                    vals.append(-t1 * np.exp(-1j * theta))
                if src_bit == 0 and tgt_bit == 1:
                    new_state = state ^ (1 << j) ^ (1 << nn_target)
                    row_idx = basis.index(new_state)
                    rows.append(row_idx)
                    cols.append(col_idx)
                    vals.append(-t1 * np.exp(1j * theta))

            nnn_target = (j + 2) % L
            if bc == "open" and j + 2 >= L:
                continue
            if t2 == 0.0:
                continue
            src_bit = (state >> j) & 1
            tgt_bit = (state >> nnn_target) & 1
            if src_bit == 1 and tgt_bit == 0:
                intermediate = (j + 1) % L
                n_int = (state >> intermediate) & 1
                phase = theta * (1 + n_int)
                new_state = state ^ (1 << j) ^ (1 << nnn_target)
                row_idx = basis.index(new_state)
                rows.append(row_idx)
                cols.append(col_idx)
                vals.append(-t2 * np.exp(-1j * phase))
            if src_bit == 0 and tgt_bit == 1:
                intermediate = (j + 1) % L
                n_int = (state >> intermediate) & 1
                phase = theta * (1 + n_int)
                new_state = state ^ (1 << j) ^ (1 << nnn_target)
                row_idx = basis.index(new_state)
                rows.append(row_idx)
                cols.append(col_idx)
                vals.append(-t2 * np.exp(1j * phase))

    H = sparse.coo_matrix((vals, (rows, cols)), shape=(dim, dim))
    return H.tocsr()
