"""Tests for the hard-core boson Fock space basis."""

import math

import pytest

from anyon_qubit_ed.basis import HardCoreBasis


@pytest.mark.parametrize(
    "L, N",
    [
        (4, 2),
        (6, 3),
        (8, 4),
        (5, 0),
        (5, 5),
        (3, 1),
    ],
)
def test_basis_size(L: int, N: int) -> None:
    basis = HardCoreBasis(L, N)
    assert len(basis) == math.comb(L, N)


@pytest.mark.parametrize("L, N", [(4, 2), (6, 3), (8, 4)])
def test_basis_particle_number(L: int, N: int) -> None:
    basis = HardCoreBasis(L, N)
    for state in basis.states:
        assert bin(state).count("1") == N


@pytest.mark.parametrize("L, N", [(4, 2), (6, 3), (8, 4)])
def test_basis_sorted(L: int, N: int) -> None:
    basis = HardCoreBasis(L, N)
    for i in range(len(basis) - 1):
        assert basis.states[i] < basis.states[i + 1]


@pytest.mark.parametrize("L, N", [(4, 2), (6, 3)])
def test_basis_lookup(L: int, N: int) -> None:
    basis = HardCoreBasis(L, N)
    for idx, state in enumerate(basis.states):
        assert basis.index(state) == idx


def test_basis_lookup_invalid() -> None:
    basis = HardCoreBasis(4, 2)
    with pytest.raises(KeyError):
        basis.index(0b1111)
    with pytest.raises(KeyError):
        basis.index(0b10001)


def test_basis_explicit_L4_N2() -> None:
    basis = HardCoreBasis(4, 2)
    expected = [0b0011, 0b0101, 0b0110, 0b1001, 0b1010, 0b1100]
    assert basis.states == expected
