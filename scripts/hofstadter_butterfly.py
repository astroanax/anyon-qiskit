"""Hofstadter butterfly: energy spectrum vs synthetic flux."""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from anyon_qubit_ed.basis import HardCoreBasis
from anyon_qubit_ed.models import grass_model
from anyon_qubit_ed.solver import solve


def compute_butterfly(L=10, filling=0.5, t2_over_t1=0.5, n_flux=200):
    N = int(L * filling)
    basis = HardCoreBasis(L, N)
    dim = len(basis)

    fluxes = np.linspace(0, 2 * np.pi, n_flux, endpoint=False)
    all_energies = np.zeros((n_flux, dim))

    for i, Phi in enumerate(fluxes):
        H = grass_model(basis, t1=1.0, t2=t2_over_t1, flux=Phi, bc="open")
        eigvals = np.sort(np.linalg.eigvalsh(H.toarray()))
        all_energies[i, :] = eigvals

    return fluxes, all_energies


def plot_butterfly(
    fluxes,
    all_energies,
    L=10,
    t2_over_t1=0.5,
    outpath="figures/hofstadter_butterfly.pdf",
):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    for j in range(all_energies.shape[1]):
        ax.plot(fluxes / np.pi, all_energies[:, j], ",", color="black", markersize=0.5)

    ax.set_xlabel(r"Flux $\Phi / \pi$")
    ax.set_ylabel(r"Energy $E / t_1$")
    ax.set_title(rf"Hofstadter butterfly ($L={L}$, $t_2/t_1={t2_over_t1}$, OBC)")
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    png_path = outpath.replace(".pdf", ".png")
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    return outpath


if __name__ == "__main__":
    L, t2_over_t1 = 10, 0.5
    fluxes, energies = compute_butterfly(
        L=L, filling=0.5, t2_over_t1=t2_over_t1, n_flux=200
    )
    path = plot_butterfly(fluxes, energies, L=L, t2_over_t1=t2_over_t1)
