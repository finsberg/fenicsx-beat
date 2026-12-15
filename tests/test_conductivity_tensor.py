"""The conductivity tensor: transversely isotropic, or orthotropic with g_in and g_en."""

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl

import beat
from beat.conductivities import define_conductivity_tensor, get_harmonic_mean_conductivity


@pytest.fixture
def mesh():
    return dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)


def _constant(mesh, values):
    return dolfinx.fem.Constant(mesh, np.array(values, dtype=float))


def _entries(mesh, M):
    """The tensor's entries, integrated over the unit cube (= the entries of a constant)."""
    return np.array(
        [
            [
                mesh.comm.allreduce(
                    dolfinx.fem.assemble_scalar(dolfinx.fem.form(M[i, j] * ufl.dx)),
                    op=MPI.SUM,
                )
                for j in range(3)
            ]
            for i in range(3)
        ],
    )


@pytest.fixture
def conductivities():
    bishop = beat.conductivities.default_conductivities("Bishop")
    return {**bishop, "g_in": 0.5 * bishop["g_it"], "g_en": 0.5 * bishop["g_et"]}


def _expected(c):
    s_l, s_t = get_harmonic_mean_conductivity(c["chi"], c["g_il"], c["g_it"], c["g_el"], c["g_et"])
    s_n, _ = get_harmonic_mean_conductivity(c["chi"], c["g_in"], c["g_it"], c["g_en"], c["g_et"])
    return s_l, s_t, s_n


def test_orthotropic_tensor_is_diagonal_in_the_fibre_frame(mesh, conductivities):
    """f0 along y, s0 along z: the default sheet normal f0 x s0 is x."""
    s_l, s_t, s_n = _expected(conductivities)
    M = define_conductivity_tensor(
        f0=_constant(mesh, [0, 1, 0]),
        s0=_constant(mesh, [0, 0, 1]),
        **conductivities,
    )
    np.testing.assert_allclose(_entries(mesh, M), np.diag([s_n, s_l, s_t]), atol=1e-14)


def test_orthotropic_tensor_takes_a_given_sheet_normal(mesh, conductivities):
    s_l, s_t, s_n = _expected(conductivities)
    M = define_conductivity_tensor(
        f0=_constant(mesh, [1, 0, 0]),
        s0=_constant(mesh, [0, 1, 0]),
        n0=_constant(mesh, [0, 0, 1]),
        **conductivities,
    )
    np.testing.assert_allclose(_entries(mesh, M), np.diag([s_l, s_t, s_n]), atol=1e-14)


def test_without_the_normal_pair_the_tensor_is_unchanged(mesh, conductivities):
    """No g_in/g_en: transversely isotropic, s0 ignored, as before."""
    plain = {k: v for k, v in conductivities.items() if k not in ("g_in", "g_en")}
    s_l, s_t, _ = _expected(conductivities)
    M = define_conductivity_tensor(
        f0=_constant(mesh, [1, 0, 0]),
        s0=_constant(mesh, [0, 1, 0]),
        **plain,
    )
    np.testing.assert_allclose(_entries(mesh, M), np.diag([s_l, s_t, s_t]), atol=1e-14)


def test_orthotropic_refusals(mesh, conductivities):
    f0 = _constant(mesh, [1, 0, 0])
    with pytest.raises(ValueError, match="s0"):
        define_conductivity_tensor(f0=f0, **conductivities)
    half = {k: v for k, v in conductivities.items() if k != "g_en"}
    with pytest.raises(ValueError, match="g_en"):
        define_conductivity_tensor(f0=f0, s0=_constant(mesh, [0, 1, 0]), **half)
