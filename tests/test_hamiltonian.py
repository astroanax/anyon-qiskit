"""Tests for Hamiltonian construction."""

import numpy as np
import pytest
from scipy import sparse

from anyon_qubit_ed.basis import HardCoreBasis
from anyon_qubit_ed.hamiltonian import build_hopping_hamiltonian


class TestHermiticity:
    @pytest.mark.parametrize("phase", [0.0, 0.5, np.pi / 3, np.pi])
    def test_nn_obc(self, phase: float) -> None:
        basis = HardCoreBasis(6, 3)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=phase, hop_range=1, bc="open")
        diff = H - H.conj().T
        assert sparse.linalg.norm(diff) < 1e-12

    @pytest.mark.parametrize("phase", [0.0, np.pi / 4])
    def test_nn_pbc(self, phase: float) -> None:
        basis = HardCoreBasis(6, 3)
        H = build_hopping_hamiltonian(
            basis, t=1.0, phase=phase, hop_range=1, bc="periodic"
        )
        diff = H - H.conj().T
        assert sparse.linalg.norm(diff) < 1e-12

    @pytest.mark.parametrize("phase", [0.0, np.pi / 3])
    def test_nnn_obc(self, phase: float) -> None:
        basis = HardCoreBasis(6, 3)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=phase, hop_range=2, bc="open")
        diff = H - H.conj().T
        assert sparse.linalg.norm(diff) < 1e-12


class TestParticleConservation:
    def test_conservation_nn_obc(self) -> None:
        basis = HardCoreBasis(6, 3)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        Hdense = H.toarray()
        rows, cols = np.nonzero(Hdense)
        for r, c in zip(rows, cols):
            nr = bin(basis.states[r]).count("1")
            nc = bin(basis.states[c]).count("1")
            assert nr == nc == basis.num_particles


class TestNNHoppingOBC:
    def test_matrix_elements(self) -> None:
        basis = HardCoreBasis(4, 2)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")
        Hd = H.toarray()

        expected = np.array(
            [
                [0, -1, 0, 0, 0, 0],
                [-1, 0, -1, -1, 0, 0],
                [0, -1, 0, 0, -1, 0],
                [0, -1, 0, 0, -1, 0],
                [0, 0, -1, -1, 0, -1],
                [0, 0, 0, 0, -1, 0],
            ],
            dtype=complex,
        )

        np.testing.assert_allclose(Hd, expected, atol=1e-12)

    def test_complex_phase(self) -> None:
        basis = HardCoreBasis(4, 2)
        phi = np.pi / 3
        H = build_hopping_hamiltonian(basis, t=1.0, phase=phi, hop_range=1, bc="open")
        Hd = H.toarray()

        np.testing.assert_allclose(Hd, Hd.conj().T, atol=1e-12)
        np.testing.assert_allclose(Hd[0, 1], -np.exp(1j * phi), atol=1e-12)
        np.testing.assert_allclose(Hd[1, 0], -np.exp(-1j * phi), atol=1e-12)


class TestNNHoppingPBC:
    def test_pbc_has_more_elements(self) -> None:
        basis = HardCoreBasis(4, 2)
        H_obc = build_hopping_hamiltonian(
            basis, t=1.0, phase=0.0, hop_range=1, bc="open"
        )
        H_pbc = build_hopping_hamiltonian(
            basis, t=1.0, phase=0.0, hop_range=1, bc="periodic"
        )
        assert H_pbc.nnz >= H_obc.nnz

    def test_pbc_wrapping(self) -> None:
        basis = HardCoreBasis(4, 2)
        H_obc = build_hopping_hamiltonian(
            basis, t=1.0, phase=0.0, hop_range=1, bc="open"
        )
        H_pbc = build_hopping_hamiltonian(
            basis, t=1.0, phase=0.0, hop_range=1, bc="periodic"
        )
        diff = (H_pbc - H_obc).toarray()
        assert np.count_nonzero(np.abs(diff) > 1e-12) > 0


class TestNNNHopping:
    def test_nnn_connects_correct_states(self) -> None:
        basis = HardCoreBasis(4, 2)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=2, bc="open")
        Hd = H.toarray()

        assert Hd.shape == (6, 6)
        np.testing.assert_allclose(Hd, Hd.conj().T, atol=1e-12)

        idx = {s: i for i, s in enumerate(basis.states)}
        assert abs(Hd[idx[0b0011], idx[0b0101]]) < 1e-12
        assert abs(Hd[idx[0b0011], idx[0b1001]]) > 1e-12


class TestFermionicLimit:
    def test_free_fermion_spectrum(self) -> None:
        L = 8
        N = 4
        basis = HardCoreBasis(L, N)
        H = build_hopping_hamiltonian(basis, t=1.0, phase=0.0, hop_range=1, bc="open")

        eigvals = np.sort(np.linalg.eigvalsh(H.toarray()))

        ks = [m * np.pi / (L + 1) for m in range(1, L + 1)]
        single_particle = [-2.0 * np.cos(k) for k in ks]
        all_N_combos = []
        from itertools import combinations

        for combo in combinations(range(L), N):
            all_N_combos.append(sum(single_particle[k] for k in combo))
        expected = np.sort(all_N_combos)

        np.testing.assert_allclose(eigvals, expected, atol=1e-10)


class TestOccupationDependentNN:
    def test_nn_trivial_phase(self) -> None:
        from anyon_qubit_ed.hamiltonian import build_anyon_hamiltonian

        L, N = 6, 3
        basis = HardCoreBasis(L, N)

        for theta in [0.3, np.pi / 4, np.pi]:
            H_anyon = build_anyon_hamiltonian(
                basis, t1=1.0, t2=0.0, theta=theta, bc="open"
            )
            H_fixed = build_hopping_hamiltonian(
                basis, t=1.0, phase=theta, hop_range=1, bc="open"
            )
            diff = (H_anyon - H_fixed).toarray()
            assert np.max(np.abs(diff)) < 1e-12


class TestOccupationDependentNNN:
    def test_nnn_phase_depends_on_intermediate(self) -> None:
        from anyon_qubit_ed.hamiltonian import build_anyon_hamiltonian

        basis = HardCoreBasis(6, 3)
        H1 = build_anyon_hamiltonian(basis, t1=0.0, t2=1.0, theta=0.0, bc="open")
        H2 = build_anyon_hamiltonian(basis, t1=0.0, t2=1.0, theta=np.pi / 3, bc="open")
        assert not np.allclose(H1.toarray(), H2.toarray())

    def test_bosonic_limit(self) -> None:
        from anyon_qubit_ed.hamiltonian import build_anyon_hamiltonian

        L, N = 6, 3
        basis = HardCoreBasis(L, N)
        H_anyon = build_anyon_hamiltonian(basis, t1=1.0, t2=0.5, theta=0.0, bc="open")
        H_nn = build_hopping_hamiltonian(
            basis, t=1.0, phase=0.0, hop_range=1, bc="open"
        )
        H_nnn = build_hopping_hamiltonian(
            basis, t=0.5, phase=0.0, hop_range=2, bc="open"
        )
        H_expected = H_nn + H_nnn
        diff = (H_anyon - H_expected).toarray()
        assert np.max(np.abs(diff)) < 1e-12

    def test_hermiticity(self) -> None:
        from anyon_qubit_ed.hamiltonian import build_anyon_hamiltonian

        basis = HardCoreBasis(6, 3)
        for theta in [0.0, np.pi / 4, np.pi / 2, np.pi]:
            H = build_anyon_hamiltonian(basis, t1=1.0, t2=0.5, theta=theta, bc="open")
            diff = H - H.conj().T
            assert sparse.linalg.norm(diff) < 1e-12
