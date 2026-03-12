"""Tests for observables."""

import numpy as np
import pytest

from anyon_qubit_ed.basis import HardCoreBasis
from anyon_qubit_ed.hamiltonian import build_hopping_hamiltonian
from anyon_qubit_ed.solver import solve
from anyon_qubit_ed.observables import (
    density_matrix,
    entanglement_entropy,
    momentum_distribution,
)


class TestMomentumDistribution:
    def test_sum_rule_obc(self) -> None:
        L, N = 8, 4
        basis = HardCoreBasis(L, N)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        _, vecs = solve(H, k=1)
        psi = vecs[:, 0]
        nk = momentum_distribution(psi, basis, bc="open")
        np.testing.assert_allclose(np.sum(nk), N, atol=1e-10)

    def test_sum_rule_pbc(self) -> None:
        L, N = 8, 4
        basis = HardCoreBasis(L, N)
        H = build_hopping_hamiltonian(
            basis, t=1.0, phase=0.0, hop_range=1, bc="periodic"
        )
        _, vecs = solve(H, k=1)
        psi = vecs[:, 0]
        nk = momentum_distribution(psi, basis, bc="periodic")
        np.testing.assert_allclose(np.sum(nk), N, atol=1e-10)


class TestDensityMatrix:
    def test_hermitian(self) -> None:
        L, N = 6, 3
        basis = HardCoreBasis(L, N)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        _, vecs = solve(H, k=1)
        psi = vecs[:, 0]
        rho = density_matrix(psi, basis)
        np.testing.assert_allclose(rho, rho.conj().T, atol=1e-12)

    def test_trace_equals_N(self) -> None:
        L, N = 6, 3
        basis = HardCoreBasis(L, N)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        _, vecs = solve(H, k=1)
        psi = vecs[:, 0]
        rho = density_matrix(psi, basis)
        np.testing.assert_allclose(np.trace(rho), N, atol=1e-10)

    def test_eigenvalues_bounded(self) -> None:
        L, N = 6, 3
        basis = HardCoreBasis(L, N)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        _, vecs = solve(H, k=1)
        psi = vecs[:, 0]
        rho = density_matrix(psi, basis)
        eigs = np.linalg.eigvalsh(rho)
        assert np.all(eigs > -1e-12)
        assert np.all(eigs < N + 1e-12)


class TestEntanglementEntropy:
    def test_product_state_zero_entropy(self) -> None:
        L, N = 4, 2
        basis = HardCoreBasis(L, N)
        psi = np.zeros(len(basis))
        idx = basis.index(0b0011)
        psi[idx] = 1.0
        S = entanglement_entropy(psi, basis, l=2)
        np.testing.assert_allclose(S, 0.0, atol=1e-12)

    def test_entropy_nonnegative(self) -> None:
        L, N = 8, 4
        basis = HardCoreBasis(L, N)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        _, vecs = solve(H, k=1)
        psi = vecs[:, 0]
        S = entanglement_entropy(psi, basis, l=4)
        assert S >= -1e-12

    def test_entropy_upper_bound(self) -> None:
        L, N = 6, 3
        basis = HardCoreBasis(L, N)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        _, vecs = solve(H, k=1)
        psi = vecs[:, 0]
        l = 3
        from math import comb, log

        dim_A = sum(
            comb(l, nA) for nA in range(N + 1) if nA <= l and (N - nA) <= (L - l)
        )
        dim_B = sum(
            comb(L - l, N - nA)
            for nA in range(N + 1)
            if nA <= l and (N - nA) <= (L - l)
        )
        max_S = np.log(min(dim_A, dim_B))
        S = entanglement_entropy(psi, basis, l=l)
        assert S <= max_S + 1e-10
