"""``BaseModel.update_matrix``: reassembling the PDE matrix after a coefficient changed.

The matrix is otherwise only assembled at construction, when dt changes and on a restart, so a
model whose conductivity changes in place keeps solving with the old one unless it asks.
"""

import functools

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl

import beat
from beat.telemetry import PerformanceMonitor

CG_AMG = {
    "ksp_type": "cg",
    "pc_type": "hypre",
    "pc_hypre_type": "boomeramg",
    "ksp_rtol": 1e-8,
    "ksp_initial_guess_nonzero": True,
}
LU = beat.base_model.BaseModel.default_parameters("direct")["petsc_options"]
SOLVERS = pytest.mark.parametrize("petsc_options", [LU, CG_AMG], ids=["LU", "CG_AMG"])


@functools.cache
def _mesh():
    """The unit square, built once for the whole module.

    Tests compare (or copy) ``x.array`` between objects built on it, entry by entry. That holds
    only on one mesh: in parallel two builds of a mesh can be partitioned and numbered
    differently (dolfinx 0.12 with OpenMPI does so between calls).
    """
    return dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)


@pytest.fixture(autouse=True, scope="module")
def _free_shared_meshes():
    yield
    _mesh.cache_clear()


def _v0(V):
    v0 = dolfinx.fem.Function(V)
    v0.interpolate(lambda x: np.sin(np.pi * x[0]) * np.cos(np.pi * x[1]))
    return v0


def monodomain(c_value, petsc_options, theta=0.5, monitor=None, rhs_matrix=True):
    """A monodomain model with conductivity ``c * I``, and its constant ``c``."""
    mesh = _mesh()
    c = dolfinx.fem.Constant(mesh, c_value)
    model = beat.MonodomainModel(
        time=dolfinx.fem.Constant(mesh, 0.0),
        mesh=mesh,
        M=c * ufl.Identity(2),
        params={"theta": theta, "petsc_options": petsc_options, "rhs_matrix": rhs_matrix},
        monitor=monitor,
    )
    return model, c


def one_step(model, v0, dt=0.1):
    """Start from ``v0``, take one step and return the new potential."""
    model.v_.x.array[:] = v0.x.array
    model.v.x.array[:] = v0.x.array
    model.step((0.0, dt))
    return model.v.x.array.copy()


@pytest.mark.parametrize("theta", [0.5, 0.0])
@SOLVERS
def test_update_matrix_gives_the_model_built_at_the_new_value(petsc_options, theta):
    a, c_a = monodomain(1.0, petsc_options, theta)
    v0 = _v0(a.V)
    one_step(a, v0)  # so its matrix and preconditioner exist
    c_a.value = 2.0
    a.update_matrix()

    b, _ = monodomain(2.0, petsc_options, theta)
    assert np.array_equal(one_step(a, v0), one_step(b, _v0(b.V)))


@SOLVERS
def test_without_update_matrix_the_old_matrix_is_used(petsc_options):
    a, c_a = monodomain(1.0, petsc_options)
    v0 = _v0(a.V)
    one_step(a, v0)
    c_a.value = 2.0
    v_a = one_step(a, v0)

    old, _ = monodomain(1.0, petsc_options)
    new, _ = monodomain(2.0, petsc_options)
    assert np.array_equal(v_a, one_step(old, _v0(old.V)))
    assert not np.array_equal(v_a, one_step(new, _v0(new.V)))


def _differs(x, y):
    """Whether ``x`` and ``y`` differ by more than 1e-6 somewhere, on any rank."""
    local = np.abs(x - y).max(initial=0.0)
    return MPI.COMM_WORLD.allreduce(local, op=MPI.MAX) > 1e-6


def test_without_update_matrix_a_right_hand_side_assembled_every_step_mixes_the_values():
    """With ``rhs_matrix`` False the right-hand side reads the new conductivity at once and
    the matrix keeps the old one, so the step is neither model's."""
    a, c_a = monodomain(1.0, LU, rhs_matrix=False)
    v0 = _v0(a.V)
    one_step(a, v0)
    c_a.value = 2.0
    v_a = one_step(a, v0)

    old, _ = monodomain(1.0, LU, rhs_matrix=False)
    new, _ = monodomain(2.0, LU, rhs_matrix=False)
    assert _differs(v_a, one_step(old, _v0(old.V)))
    assert _differs(v_a, one_step(new, _v0(new.V)))


class _CountingMonitor(PerformanceMonitor):
    def __init__(self):
        super().__init__(comm=MPI.COMM_WORLD)
        self.calls: dict[str, int] = {}

    def track_time(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1
        return super().track_time(name)


def test_update_matrix_is_timed():
    monitor = _CountingMonitor()
    model, _ = monodomain(1.0, LU, monitor=monitor)
    assert "pde_update_matrices" not in monitor.calls
    model.update_matrix()
    assert monitor.calls["pde_update_matrices"] == 1
    assert "pde_update_matrices" in monitor.timings


def bidomain(c_value):
    """A bidomain model with ``M_i = c * I`` and a fixed ``M_e = 2 * I``, and its constant ``c``.

    Only ``M_i`` depends on ``c``, so the extracellular potential that goes with a given ``v``
    changes with it.
    """
    mesh = _mesh()
    c = dolfinx.fem.Constant(mesh, c_value)
    model = beat.BidomainModel(
        time=dolfinx.fem.Constant(mesh, 0.0),
        mesh=mesh,
        M_i=c * ufl.Identity(2),
        M_e=2 * ufl.Identity(2),
    )
    return model, c


def test_update_matrix_on_the_bidomain_model():
    """After the call the step is the first step of the model built at the new value: the
    matrix is reassembled and the old extracellular potential is solved again from ``v_``
    with the new conductivities, as that model does before its first step."""
    a, c_a = bidomain(1.0)
    v0 = _v0(a.V)
    one_step(a, v0)
    c_a.value = 2.0
    a.update_matrix()
    v_a = one_step(a, v0)

    b, _ = bidomain(2.0)
    v_b = one_step(b, _v0(b.V))
    if MPI.COMM_WORLD.size == 1:
        assert np.array_equal(v_a, v_b)
        assert np.array_equal(a.u_e.x.array, b.u_e.x.array)
    else:
        # The parallel bidomain solve is not bit-reproducible: on 2 ranks two identical
        # bidomain models differ at ~1e-17 in a few percent of runs (2 of 30 trials).
        assert np.allclose(v_a, v_b, rtol=0, atol=1e-14)
        assert np.allclose(a.u_e.x.array, b.u_e.x.array, rtol=0, atol=1e-14)


def test_without_update_matrix_the_bidomain_mixes_the_values():
    """The bidomain model assembles its right-hand side every step, so without the call the
    step reads the new conductivity there and the old one in the matrix: neither model's."""
    a, c_a = bidomain(1.0)
    v0 = _v0(a.V)
    one_step(a, v0)
    c_a.value = 2.0

    others = [bidomain(1.0)[0], bidomain(2.0)[0]]
    for other in others:
        # As in the test above: the same old extracellular potential as a's
        one_step(other, _v0(other.V))
        other.ue_.x.array[:] = a.ue_.x.array
    v_a = one_step(a, v0)
    for other in others:
        assert _differs(v_a, one_step(other, _v0(other.V)))
        assert _differs(a.u_e.x.array, other.u_e.x.array)
