"""Pre-built physics models wrapping Hamiltonian constructors."""

from __future__ import annotations

from typing import Optional

from scipy import sparse

from .basis import HardCoreBasis
from .hamiltonian import build_hopping_hamiltonian, build_anyon_hamiltonian


def grass_model(
    basis: HardCoreBasis,
    t1: float = 1.0,
    t2: float = 1.0,
    phi1: Optional[float] = None,
    phi2: Optional[float] = None,
    flux: Optional[float] = None,
    delta: float = 0.0,
    bc: str = "open",
) -> sparse.spmatrix:
    if flux is not None:
        phi1 = flux / 2.0 + delta
        phi2 = delta
    elif phi1 is None or phi2 is None:
        phi1 = phi1 if phi1 is not None else 0.0
        phi2 = phi2 if phi2 is not None else 0.0

    H_nn = build_hopping_hamiltonian(basis, t=t1, phase=phi1, hop_range=1, bc=bc)
    H_nnn = build_hopping_hamiltonian(basis, t=t2, phase=phi2, hop_range=2, bc=bc)
    return H_nn + H_nnn


def anyon_hubbard_model(
    basis: HardCoreBasis,
    t1: float = 1.0,
    t2: float = 0.0,
    theta: float = 0.0,
    bc: str = "open",
) -> sparse.spmatrix:
    return build_anyon_hamiltonian(basis, t1=t1, t2=t2, theta=theta, bc=bc)
