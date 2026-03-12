"""Trotter circuit fidelity vs number of Trotter steps."""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.linalg import expm
from qiskit.quantum_info import Operator

from anyon_qubit_ed.circuit import hamiltonian_to_pauli_op, trotter_circuit


def compute_fidelity_sweep(
    L=4, t1=1.0, t2=0.5, phi1=0.4, phi2=0.0, time=5.0, steps_list=None
):
    if steps_list is None:
        steps_list = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50]

    op = hamiltonian_to_pauli_op(L, t1=t1, t2=t2, phi1=phi1, phi2=phi2, bc="open")
    H_mat = op.to_matrix()
    exact_U = expm(-1j * H_mat * time)

    psi0 = np.zeros(2**L, dtype=complex)
    psi0[0b0011] = 1.0
    psi_exact = exact_U @ psi0

    fidelities = np.zeros(len(steps_list))
    for i, n in enumerate(steps_list):
        qc = trotter_circuit(op, time=time, n_steps=n)
        qc_decomposed = qc.decompose(reps=10)
        trotter_U = Operator(qc_decomposed).data
        psi_trotter = trotter_U @ psi0
        fidelities[i] = abs(np.vdot(psi_exact, psi_trotter)) ** 2

    return np.array(steps_list), fidelities


def plot_fidelity(steps, fidelities, L=4, time=5.0):
    os.makedirs("figures", exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    ax1.plot(steps, fidelities, "ko-", markersize=4, linewidth=0.8)
    ax1.set_xlabel("Trotter steps")
    ax1.set_ylabel("Fidelity")
    ax1.set_title("Fidelity vs Trotter steps")
    ax1.axhline(0.99, color="gray", linestyle="--", linewidth=0.6)
    ax1.set_ylim(min(fidelities.min() - 0.02, 0.0), 1.005)

    infidelity = 1.0 - fidelities
    mask = infidelity > 1e-14
    ax2.loglog(steps[mask], infidelity[mask], "ko-", markersize=4, linewidth=0.8)
    if np.sum(mask) >= 2:
        log_s = np.log(steps[mask].astype(float))
        log_e = np.log(infidelity[mask])
        slope, intercept = np.polyfit(log_s, log_e, 1)
        fit_line = np.exp(intercept) * steps[mask].astype(float) ** slope
        ax2.loglog(
            steps[mask],
            fit_line,
            "r--",
            linewidth=0.8,
            label=rf"$\propto n^{{{slope:.1f}}}$",
        )
        ax2.legend()
    ax2.set_xlabel("Trotter steps")
    ax2.set_ylabel(r"$1 - F$")
    ax2.set_title("Infidelity (log-log)")

    fig.suptitle(
        rf"Trotter convergence ($L={L}$, $T={time}$, 2nd order Suzuki-Trotter)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig("figures/circuit_comparison.pdf", dpi=300)
    fig.savefig("figures/circuit_comparison.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    L = 4
    steps, fid = compute_fidelity_sweep(
        L=L, t1=1.0, t2=0.5, phi1=0.4, phi2=0.0, time=5.0
    )
    plot_fidelity(steps, fid, L=L, time=5.0)
