"""Tests for pre-built models."""

import numpy as np
import pytest

from anyon_qubit_ed.basis import HardCoreBasis
from anyon_qubit_ed.hamiltonian import build_hopping_hamiltonian
from anyon_qubit_ed.models import grass_model, anyon_hubbard_model


class TestGrassModel:
    def test_trivial_flux(self) -> None:
        L, N = 6, 3
        basis = HardCoreBasis(L, N)
        H_grass = grass_model(basis, t1=1.0, t2=0.5, phi1=0.0, phi2=0.0, bc="open")
        H_nn = build_hopping_hamiltonian(
            basis, t=1.0, phase=0.0, hop_range=1, bc="open"
        )
        H_nnn = build_hopping_hamiltonian(
            basis, t=0.5, phase=0.0, hop_range=2, bc="open"
        )
        diff = (H_grass - H_nn - H_nnn).toarray()
        assert np.max(np.abs(diff)) < 1e-12

    def test_flux_parameterization(self) -> None:
        L, N = 6, 3
        basis = HardCoreBasis(L, N)
        Phi = np.pi / 3
        H1 = grass_model(basis, t1=1.0, t2=0.5, phi1=Phi / 2, phi2=0.0, bc="open")
        H2 = grass_model(basis, t1=1.0, t2=0.5, flux=Phi, bc="open")
        diff = (H1 - H2).toarray()
        assert np.max(np.abs(diff)) < 1e-12

    def test_hermiticity(self) -> None:
        L, N = 6, 3
        basis = HardCoreBasis(L, N)
        H = grass_model(basis, t1=1.0, t2=0.3, flux=np.pi / 4, bc="open")
        diff = H - H.conj().T
        assert np.max(np.abs(diff.toarray())) < 1e-12


class TestAnyonHubbardModel:
    def test_bosonic_limit(self) -> None:
        L, N = 6, 3
        basis = HardCoreBasis(L, N)
        H = anyon_hubbard_model(basis, t1=1.0, t2=0.5, theta=0.0, bc="open")
        H_nn = build_hopping_hamiltonian(
            basis, t=1.0, phase=0.0, hop_range=1, bc="open"
        )
        H_nnn = build_hopping_hamiltonian(
            basis, t=0.5, phase=0.0, hop_range=2, bc="open"
        )
        diff = (H - H_nn - H_nnn).toarray()
        assert np.max(np.abs(diff)) < 1e-12
