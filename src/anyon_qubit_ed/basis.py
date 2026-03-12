"""Hard-core boson Fock space basis.

Each site holds 0 or 1 particle (hard-core constraint).
States are encoded as binary integers: bit j is set when site j is occupied.
The basis is restricted to a fixed particle-number sector with N particles on L sites.
"""

from __future__ import annotations

import math
from typing import Sequence


class HardCoreBasis:
    """Complete Fock basis for N hard-core bosons on L sites.

    Parameters
    ----------
    num_sites : int
        Number of lattice sites (L).
    num_particles : int
        Number of particles (N).  Must satisfy 0 <= N <= L.

    Attributes
    ----------
    num_sites : int
    num_particles : int
    states : list[int]
        All basis states (binary integers) sorted in ascending order.
    """

    def __init__(self, num_sites: int, num_particles: int) -> None:
        if not (0 <= num_particles <= num_sites):
            raise ValueError(
                f"Need 0 <= num_particles <= num_sites, got N={num_particles}, L={num_sites}"
            )
        self.num_sites = num_sites
        self.num_particles = num_particles
        self.states: list[int] = self._enumerate()
        self._index: dict[int, int] = {s: i for i, s in enumerate(self.states)}

    def __len__(self) -> int:
        return len(self.states)

    def index(self, state: int) -> int:
        """Return the index of *state* in the basis.

        Raises
        ------
        KeyError
            If *state* is not a valid basis state in this sector.
        """
        try:
            return self._index[state]
        except KeyError:
            raise KeyError(
                f"State {state} (0b{state:0{self.num_sites}b}) not in "
                f"the (L={self.num_sites}, N={self.num_particles}) basis"
            ) from None

    @property
    def dim(self) -> int:
        """Hilbert space dimension = C(L, N)."""
        return math.comb(self.num_sites, self.num_particles)

    def _enumerate(self) -> list[int]:
        """Generate all integers in [0, 2^L) with exactly N bits set, sorted."""
        L = self.num_sites
        N = self.num_particles
        states: list[int] = []
        for s in range(1 << L):
            if bin(s).count("1") == N:
                states.append(s)
        return states
