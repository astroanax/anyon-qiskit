"""Tests for Qiskit circuit mapping."""

import numpy as np
import pytest

from anyon_qubit_ed.basis import HardCoreBasis
from anyon_qubit_ed.hamiltonian import build_hopping_hamiltonian
from anyon_qubit_ed.circuit import hamiltonian_to_pauli_op, trotter_circuit


class TestSparsePauliOp:
    def test_qubit_count(self) -> None:
        L = 4
        op = hamiltonian_to_pauli_op(L, t1=1.0, t2=0.0, phi1=0.0, phi2=0.0, bc="open")
        assert op.num_qubits == L

    def test_nn_real_term_count(self) -> None:
        L = 4
        op = hamiltonian_to_pauli_op(L, t1=1.0, t2=0.0, phi1=0.0, phi2=0.0, bc="open")
        assert len(op) == 2 * (L - 1)

    def test_nn_complex_term_count(self) -> None:
        L = 4
        op = hamiltonian_to_pauli_op(
            L, t1=1.0, t2=0.0, phi1=np.pi / 3, phi2=0.0, bc="open"
        )
        non_zero = [c for c in op.coeffs if abs(c) > 1e-14]
        assert len(non_zero) == 4 * (L - 1)

    def test_pauli_op_matches_ed(self) -> None:
        L = 4
        N = 2
        op = hamiltonian_to_pauli_op(L, t1=1.0, t2=0.3, phi1=0.2, phi2=0.1, bc="open")
        full_matrix = op.to_matrix()

        basis = HardCoreBasis(L, N)
        H_nn = build_hopping_hamiltonian(
            basis, t=1.0, phase=0.2, hop_range=1, bc="open"
        )
        H_nnn = build_hopping_hamiltonian(
            basis, t=0.3, phase=0.1, hop_range=2, bc="open"
        )
        H_ed = (H_nn + H_nnn).toarray()

        ed_eigvals = np.sort(np.linalg.eigvalsh(H_ed))
        full_eigvals = np.sort(np.linalg.eigvalsh(full_matrix))

        for ev in ed_eigvals:
            assert np.min(np.abs(full_eigvals - ev)) < 1e-10


class TestTrotterCircuit:
    def test_circuit_qubit_count(self) -> None:
        L = 4
        op = hamiltonian_to_pauli_op(L, t1=1.0, t2=0.0, phi1=0.0, phi2=0.0, bc="open")
        qc = trotter_circuit(op, time=1.0, n_steps=10)
        assert qc.num_qubits == L

    def test_trotter_fidelity(self) -> None:
        L = 4
        op = hamiltonian_to_pauli_op(L, t1=1.0, t2=0.0, phi1=0.0, phi2=0.0, bc="open")

        H_mat = op.to_matrix()
        t = 1.0
        exact_U = np.linalg.matrix_power(np.eye(2**L, dtype=complex), 1)
        from scipy.linalg import expm

        exact_U = expm(-1j * H_mat * t)

        qc = trotter_circuit(op, time=t, n_steps=50)
        from qiskit.quantum_info import Operator

        trotter_U = Operator(qc.decompose(reps=10)).data

        psi0 = np.zeros(2**L, dtype=complex)
        psi0[0b0011] = 1.0

        psi_exact = exact_U @ psi0
        psi_trotter = trotter_U @ psi0

        fidelity = abs(np.vdot(psi_exact, psi_trotter)) ** 2
        assert fidelity > 0.99
