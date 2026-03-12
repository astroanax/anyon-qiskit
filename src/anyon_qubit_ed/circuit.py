"""Qiskit circuit mapping for the fixed-phase hard-core boson model."""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.synthesis import SuzukiTrotter


def hamiltonian_to_pauli_op(
    num_sites: int,
    t1: float = 1.0,
    t2: float = 0.0,
    phi1: float = 0.0,
    phi2: float = 0.0,
    bc: str = "open",
) -> SparsePauliOp:
    L = num_sites
    pauli_list = []

    def _add_bond(j: int, k: int, t: float, phi: float) -> None:
        xx_coeff = -t * np.cos(phi) / 2.0
        yy_coeff = -t * np.cos(phi) / 2.0
        xy_coeff = t * np.sin(phi) / 2.0
        yx_coeff = -t * np.sin(phi) / 2.0

        for label, coeff in [
            ("XX", xx_coeff),
            ("YY", yy_coeff),
            ("XY", xy_coeff),
            ("YX", yx_coeff),
        ]:
            if abs(coeff) < 1e-15:
                continue
            pauli_str = ["I"] * L
            pauli_str[j] = label[0]
            pauli_str[k] = label[1]
            pauli_list.append(("".join(reversed(pauli_str)), coeff))

    for j in range(L):
        k = j + 1
        if k >= L:
            if bc != "periodic":
                continue
            k = k % L
        _add_bond(j, k, t1, phi1)

    if t2 != 0.0:
        for j in range(L):
            k = j + 2
            if k >= L:
                if bc != "periodic":
                    continue
                k = k % L
            _add_bond(j, k, t2, phi2)

    return SparsePauliOp.from_list(pauli_list).simplify()


def trotter_circuit(
    hamiltonian: SparsePauliOp,
    time: float = 1.0,
    n_steps: int = 10,
) -> QuantumCircuit:
    evo_gate = PauliEvolutionGate(
        hamiltonian,
        time=time,
        synthesis=SuzukiTrotter(order=2, reps=n_steps),
    )
    qc = QuantumCircuit(hamiltonian.num_qubits)
    qc.append(evo_gate, range(hamiltonian.num_qubits))
    return qc
