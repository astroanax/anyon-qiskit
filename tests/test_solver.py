"""Tests for the eigenvalue solver."""

import numpy as np
import pytest
from scipy import sparse

from anyon_qubit_ed.basis import HardCoreBasis
from anyon_qubit_ed.hamiltonian import build_hopping_hamiltonian
from anyon_qubit_ed.solver import solve


class TestSolver:
    def test_returns_requested_number(self) -> None:
        basis = HardCoreBasis(8, 4)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        energies, states = solve(H, k=4)
        assert len(energies) == 4
        assert states.shape == (len(basis), 4)

    def test_eigenstates_normalized(self) -> None:
        basis = HardCoreBasis(8, 4)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        energies, states = solve(H, k=4)
        for i in range(4):
            norm = np.linalg.norm(states[:, i])
            np.testing.assert_allclose(norm, 1.0, atol=1e-12)

    def test_ground_state_energy_free_fermions(self) -> None:
        L = 8
        N = 4
        basis = HardCoreBasis(L, N)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        energies, _ = solve(H, k=1)

        ks = [m * np.pi / (L + 1) for m in range(1, L + 1)]
        single_particle = sorted([-2.0 * np.cos(k) for k in ks])
        expected_gs = sum(single_particle[:N])
        np.testing.assert_allclose(energies[0], expected_gs, atol=1e-10)

    def test_energies_sorted(self) -> None:
        basis = HardCoreBasis(8, 4)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        energies, _ = solve(H, k=6)
        for i in range(len(energies) - 1):
            assert energies[i] <= energies[i + 1] + 1e-12
