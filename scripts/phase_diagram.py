"""Ground state properties as a function of statistical angle theta."""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from anyon_qubit_ed.basis import HardCoreBasis
from anyon_qubit_ed.models import anyon_hubbard_model
from anyon_qubit_ed.solver import solve
from anyon_qubit_ed.observables import (
    density_matrix,
    momentum_distribution,
    entanglement_entropy,
)


def compute_phase_diagram(L=8, filling=0.5, t2_over_t1=0.5, n_theta=100):
    N = int(L * filling)
    basis = HardCoreBasis(L, N)
    thetas = np.linspace(0, np.pi, n_theta)

    gs_energies = np.zeros(n_theta)
    gaps = np.zeros(n_theta)
    entropies = np.zeros(n_theta)
    nk_array = np.zeros((n_theta, L))

    for i, theta in enumerate(thetas):
        H = anyon_hubbard_model(basis, t1=1.0, t2=t2_over_t1, theta=theta, bc="open")
        eigvals, eigvecs = solve(H, k=2)
        gs_energies[i] = eigvals[0]
        gaps[i] = eigvals[1] - eigvals[0] if len(eigvals) > 1 else 0.0
        psi = eigvecs[:, 0]
        entropies[i] = entanglement_entropy(psi, basis, L // 2)
        nk_array[i, :] = momentum_distribution(psi, basis, bc="open")

    return thetas, gs_energies, gaps, entropies, nk_array


def plot_phase_diagram(
    thetas, gs_energies, gaps, entropies, nk_array, L=8, t2_over_t1=0.5
):
    os.makedirs("figures", exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    axes[0, 0].plot(thetas / np.pi, gs_energies, "k-", linewidth=0.8)
    axes[0, 0].set_xlabel(r"$\theta / \pi$")
    axes[0, 0].set_ylabel(r"$E_0 / t_1$")
    axes[0, 0].set_title("Ground state energy")

    axes[0, 1].plot(thetas / np.pi, gaps, "k-", linewidth=0.8)
    axes[0, 1].set_xlabel(r"$\theta / \pi$")
    axes[0, 1].set_ylabel(r"$\Delta E / t_1$")
    axes[0, 1].set_title("Energy gap")

    axes[1, 0].plot(thetas / np.pi, entropies, "k-", linewidth=0.8)
    axes[1, 0].set_xlabel(r"$\theta / \pi$")
    axes[1, 0].set_ylabel(r"$S_\mathrm{vN}$")
    axes[1, 0].set_title("Entanglement entropy (half-chain)")

    ks = np.arange(1, L + 1) * np.pi / (L + 1)
    K, T = np.meshgrid(ks, thetas / np.pi)
    mesh = axes[1, 1].pcolormesh(T, K / np.pi, nk_array, shading="auto", cmap="inferno")
    fig.colorbar(mesh, ax=axes[1, 1], label=r"$n(k)$")
    axes[1, 1].set_xlabel(r"$\theta / \pi$")
    axes[1, 1].set_ylabel(r"$k / \pi$")
    axes[1, 1].set_title("Momentum distribution")

    fig.suptitle(
        rf"Anyon-Hubbard model ($L={L}$, $N={L // 2}$, $t_2/t_1={t2_over_t1}$, OBC)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig("figures/phase_diagram.pdf", dpi=300)
    fig.savefig("figures/phase_diagram.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    L, t2 = 8, 0.5
    thetas, E0, gap, S, nk = compute_phase_diagram(
        L=L, filling=0.5, t2_over_t1=t2, n_theta=100
    )
    plot_phase_diagram(thetas, E0, gap, S, nk, L=L, t2_over_t1=t2)
