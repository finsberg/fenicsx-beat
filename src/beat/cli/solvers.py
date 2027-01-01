"""Build the PDE model and ODE solver for the configured backends."""

import importlib
import logging
import shutil
from typing import Any, Mapping, cast

from mpi4py import MPI

import dolfinx
import numpy as np

from ..base_model import BaseModel
from ..monodomain_model import MonodomainModel
from ..odesolver import BaseDolfinODESolver, DolfinMultiODESolver, DolfinODESolver
from ..reaction_eikonal import ExponentialFoot, FootCurrentODESolver
from ..telemetry import NullMonitor
from .activation import refuse_early
from .cellmodel import CellModel, c_step
from .config import (
    ActivationConfig,
    ConfigError,
    DolfinODE,
    FootConfig,
    IrksomeODE,
    NoPDE,
    SolverConfig,
    ms,
)
from .sources import naming
from .stimulus import StimulusSet

logger = logging.getLogger(__name__)

_HINTS = {
    "irksome": (
        "The irksome backend needs Irksome. The PyPI release is broken for dolfinx; install "
        'with: pip install "irksome[dolfinx] @ git+https://github.com/firedrakeproject/Irksome.git"'
    ),
    "dolfinx_external_operator": (
        "The external_operator backend needs dolfinx-external-operator: "
        'pip install "fenicsx-beat[external_operator]"'
    ),
}


def _require(module: str):
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ConfigError(_HINTS[module]) from e


def check_backends_available(solver: SolverConfig, comm: MPI.Intracomm = MPI.COMM_WORLD) -> None:
    """Refuse a backend that cannot run here, before anything is built.

    The C checks are agreed over ``comm`` (a rank that lacks the compiler or OpenMP refuses for
    every rank), so no rank refuses while another goes on into the collective compile.
    """
    if solver.pde.type == "irksome" or solver.ode.type == "irksome":
        _require("irksome")
    if solver.ode.type == "external_operator":
        _require("dolfinx_external_operator")
    if solver.ode.type == "dolfin" and solver.ode.backend == "c":
        from .. import c_backend

        compiler = c_backend.default_compiler()
        has_compiler = comm.allreduce(shutil.which(compiler) is not None, op=MPI.LAND)
        if not has_compiler:
            raise ConfigError(
                f"solver.ode.backend = 'c' needs a C compiler, and {compiler!r} was not found: "
                "install one, set $CC, or use backend = 'numpy'",
            )
        if solver.ode.threads > 1 and not comm.allreduce(
            c_backend.openmp_available(compiler),
            op=MPI.LAND,
        ):
            raise ConfigError(
                f"solver.ode.threads = {solver.ode.threads} needs OpenMP, which {compiler!r} "
                "cannot build: use threads = 1",
            )


def _tableau(tableau: str, stages: int):
    irksome = _require("irksome")
    if not hasattr(irksome, tableau):
        raise ConfigError(f"Unknown Irksome tableau {tableau!r}")
    return getattr(irksome, tableau)(stages)


def _irksome_fun(cell: CellModel):
    """Build the continuous-time, UFL-valued right-hand side the Irksome ODE backend needs.

    ``cell.fun`` (from ``beat.cli.cellmodel.build_cell_model``) is a discrete-time stepping
    scheme -- e.g. generalized Rush-Larsen -- called as ``fun(states, t, parameters, dt) ->
    new_states``, generated with gotranx's NumPy backend (``numpy.where`` for conditionals,
    etc.); ``IrksomeODESolver``/``IrksomeMultiODESolver`` instead evaluate ``F`` (a UFL form)
    once per stage and need ``fun(states, t, parameters) -> list[ufl.core.expr.Expr]``, the
    *continuous* ODE right-hand side, on UFL operands (``ufl.conditional`` instead of
    ``numpy.where``). Neither is a drop-in for the other, so this regenerates the right-hand
    side from ``cell.ode_file`` with gotranx's UFL backend instead of reusing ``cell.fun``.
    Not cached: this is a few milliseconds, done once at CLI start-up (model construction),
    never per time step.
    """
    import gotranx

    ode = gotranx.load_ode(cell.ode_file)
    code = gotranx.cli.gotran2ufl.get_code(ode)
    module: dict = {}
    exec(compile(code, str(cell.ode_file), "exec"), module)
    rhs = module["rhs"]

    def fun(states, t, parameters):
        return rhs(t, states, parameters)

    return fun


def ode_space(mesh: dolfinx.mesh.Mesh) -> dolfinx.fem.FunctionSpace:
    return dolfinx.fem.functionspace(mesh, ("Lagrange", 1))


def _broadcast_states(states: np.ndarray, num_states: int, num_points: int) -> np.ndarray:
    """Broadcast a per-state array (shape ``(num_states,)``, one scalar per state, the shape
    ``build_cell_model`` produces) to per-point shape ``(num_states, num_points)``.

    ``DolfinODESolver``/``DolfinMultiODESolver`` and the ``*Multi*`` Irksome/external-operator
    solvers all do this broadcast themselves; the single-region ``IrksomeODESolver`` and
    ``ExternalOperatorODESolver`` do not (they index ``init_states[i, :]``/``init_states[i, :]``
    assuming it is already per-point), so it is done here before constructing them.
    """
    shape = (num_states, num_points)
    if np.shape(states) == shape:
        return np.copy(states)
    values = np.zeros(shape)
    values.T[:] = states
    return values


#: Default options that belong to the default's own KSP or PC, dropped when the user's options
#: choose another one: a warm start is refused by ``preonly``, and BoomerAMG's and MUMPS's
#: settings belong to those preconditioner types
_KSP_SPECIFIC = ("ksp_initial_guess_nonzero",)
_PC_SPECIFIC = ("pc_hypre_type", "pc_factor_mat_solver_type")
#: Factorizations that get MUMPS unless the user names another solver type: PETSc's own LU
#: and Cholesky cannot factor a matrix distributed over several ranks
_FACTORIZATIONS = ("lu", "cholesky")


def layer_petsc_options(
    defaults: Mapping[str, Any],
    user: Mapping[str, Any],
) -> dict[str, Any]:
    """The user's PETSc options over the linear solver's defaults.

    When the user chooses a ``ksp_type`` other than the default's, the default's
    ``ksp_initial_guess_nonzero`` is dropped unless the user sets it too; when the user chooses
    a ``pc_type`` other than the default's, the default's ``pc_hypre_type`` and
    ``pc_factor_mat_solver_type`` are dropped unless the user sets them. Otherwise
    ``{ksp_type = "preonly", pc_type = "jacobi"}`` over the iterative default would inherit the
    warm start, which ``preonly`` refuses at the first solve. Repeating the default's own type
    (``ksp_type = "cg"`` to change ``ksp_rtol``) keeps everything.

    A ``pc_type`` of ``"lu"`` or ``"cholesky"`` gets ``pc_factor_mat_solver_type = "mumps"``
    unless the user sets a solver type, as beat's direct default does: PETSc's own
    factorization cannot factor a matrix distributed over several ranks.
    """

    def chooses_another(key: str) -> bool:
        return key in user and user[key] != defaults.get(key)

    dropped: set[str] = set()
    if chooses_another("ksp_type"):
        dropped.update(_KSP_SPECIFIC)
    if chooses_another("pc_type"):
        dropped.update(_PC_SPECIFIC)
    options = {
        **{key: value for key, value in defaults.items() if key not in dropped},
        **user,
    }
    if options.get("pc_type") in _FACTORIZATIONS:
        options.setdefault("pc_factor_mat_solver_type", "mumps")
    return options


def build_pde(
    solver: SolverConfig,
    mesh: dolfinx.mesh.Mesh,
    time: dolfinx.fem.Constant,
    M,
    stimuli: StimulusSet,
    C_m: float,
    monitor,
) -> BaseModel:
    assert not isinstance(solver.pde, NoPDE)  # the caller builds no PDE then
    petsc = layer_petsc_options(
        BaseModel.default_parameters(solver.pde.linear_solver)["petsc_options"],
        solver.petsc_options,
    )
    params: dict[str, Any] = {"petsc_options": petsc}
    kwargs = dict(time=time, mesh=mesh, M=M, I_s=stimuli.stimuli or None, C_m=C_m)
    if solver.pde.type == "theta":
        params["theta"] = solver.pde.theta
        params["lump_mass"] = solver.pde.lump_mass
        return MonodomainModel(params=params, monitor=monitor or NullMonitor(), **kwargs)

    from ..irksome_model import IrksomeMonodomainModel

    return IrksomeMonodomainModel(
        butcher_tableau=_tableau(solver.pde.tableau, solver.pde.stages),
        params=params,
        monitor=monitor or NullMonitor(),
        **kwargs,
    )


def _per_node(
    parameters: np.ndarray,
    node_parameters: Mapping[str, np.ndarray | float],
    module: Mapping[str, Any],
    nodes: np.ndarray,
) -> np.ndarray:
    """``parameters`` (one value each) at every one of ``nodes`` (one bool per dof), with those of
    ``node_parameters`` in place: shape ``(num_parameters, number of nodes)``. C-contiguous, as
    the C step requires."""
    values = np.repeat(np.asarray(parameters, dtype=np.float64)[:, None], np.sum(nodes), axis=1)
    for name, value in node_parameters.items():
        values[module["parameter"][name]] = value[nodes] if isinstance(value, np.ndarray) else value
    return np.ascontiguousarray(values)


def build_ode(
    solver: SolverConfig,
    cell: CellModel,
    markers: dolfinx.fem.Function | None,
    mesh: dolfinx.mesh.Mesh,
    v_pde: dolfinx.fem.Function | None,
    time: dolfinx.fem.Constant,
    monitor,
    node_parameters: Mapping[str, np.ndarray | float] | None = None,
) -> BaseDolfinODESolver:
    """The cell solver on ``mesh``, sharing ``v_pde`` with the PDE model; without a PDE
    (``v_pde=None``) its own ``v_ode`` is both.

    ``node_parameters`` are cell parameters, by name, that take the place of every region's: one
    value, or one per dof of the ODE space (``[solver.ode] type = "dolfin"`` only).
    """
    v_ode = dolfinx.fem.Function(ode_space(mesh))
    if v_pde is None:
        v_pde = v_ode
    n = len(cell.state_names)
    multi = markers is not None
    monitor = monitor or NullMonitor()
    kind = solver.ode.type
    fun = cell.fun
    if isinstance(solver.ode, DolfinODE) and solver.ode.backend == "c":
        fun = c_step(cell, solver.ode.threads, cast(MPI.Intracomm, mesh.comm))
    parameters = cell.parameters
    if node_parameters is not None:
        assert kind == "dolfin"  # Config refuses the others
        region = np.zeros(v_ode.x.array.size) if markers is None else markers.x.array
        parameters = {
            i: _per_node(p, node_parameters, cell.module, region == i)
            for i, p in parameters.items()
        }

    if not multi:
        states, params = cell.init_states[0], parameters[0]
        common = dict(
            v_ode=v_ode,
            v_pde=v_pde,
            num_states=n,
            v_index=cell.v_index,
            parameters=params,
            monitor=monitor,
        )
        if kind == "dolfin":
            # DolfinODESolver broadcasts a per-state (num_states,) array itself.
            return DolfinODESolver(fun=fun, init_states=states, **common)

        # IrksomeODESolver/ExternalOperatorODESolver index init_states[i, :] directly and do
        # not broadcast a per-state scalar array themselves (unlike DolfinODESolver and the
        # *Multi* variants of all three backends), so do it here.
        init_states = _broadcast_states(states, n, v_ode.x.array.size)
        if kind == "irksome":
            from ..irksome_odesolver import IrksomeODESolver

            assert isinstance(solver.ode, IrksomeODE)
            return IrksomeODESolver(
                fun=_irksome_fun(cell),
                butcher_tableau=_tableau(solver.ode.tableau, solver.ode.stages),
                time=time,
                init_states=init_states,
                **common,
            )
        from ..external_operator_odesolver import ExternalOperatorODESolver

        return ExternalOperatorODESolver(fun=cell.fun, init_states=init_states, **common)

    ids = list(cell.init_states)
    common = dict(
        v_ode=v_ode,
        v_pde=v_pde,
        markers=markers,
        init_states=cell.init_states,
        num_states={i: n for i in ids},
        v_index={i: cell.v_index for i in ids},
        parameters=parameters,
        monitor=monitor,
    )
    if kind == "dolfin":
        return DolfinMultiODESolver(fun={i: fun for i in ids}, **common)
    if kind == "irksome":
        from ..irksome_odesolver import IrksomeMultiODESolver

        assert isinstance(solver.ode, IrksomeODE)
        irksome_fun = _irksome_fun(cell)
        return IrksomeMultiODESolver(
            fun={i: irksome_fun for i in ids},
            butcher_tableau=_tableau(solver.ode.tableau, solver.ode.stages),
            time=time,
            **common,
        )
    from ..external_operator_odesolver import ExternalOperatorMultiODESolver

    return ExternalOperatorMultiODESolver(fun={i: cell.fun for i in ids}, **common)


def _check_foot_threshold(ode: BaseDolfinODESolver, foot: FootConfig) -> None:
    """Refuse a foot that would never act on some node, whose v in ``ode`` is not below ``V_th``."""
    ode.to_dolfin()
    V = ode.v_ode.function_space
    v = ode.v_ode.x.array[: V.dofmap.index_map.size_local].real
    above = v[v >= foot.V_th]
    count = V.mesh.comm.allreduce(len(above), op=MPI.SUM)
    if not count:
        return
    highest = V.mesh.comm.allreduce(float(above.max(initial=-np.inf)), op=MPI.MAX)
    raise ConfigError(
        f"activation.foot.V_th = {foot.V_th:g}: the foot current acts only below it, and the cell "
        f"model starts at or above it, at up to v = {highest:g} at {count} nodes, which would "
        "never be activated. Set activation.foot.V_th above the resting v, and activation.foot.A "
        "to suit the range of v: the defaults are for a v in mV",
    )


def with_foot(
    ode: BaseDolfinODESolver,
    t_a: dolfinx.fem.Function,
    conf: ActivationConfig,
) -> FootCurrentODESolver:
    """``ode`` with the foot current of ``[activation.foot]`` at ``t_a`` (ms) after ``start``, and
    again every ``period``.

    Refused, on every rank, if a node would not fire: one whose time is before t = 0, or whose v
    in ``ode`` is not below ``foot.V_th``. So ``ode`` must hold its initial states: load a
    checkpoint afterwards.
    """
    V = t_a.function_space
    times = dolfinx.fem.Function(V, name=t_a.name)
    times.x.array[:] = t_a.x.array + ms(conf.start)
    with naming('activation.method = "eikonal"'):
        refuse_early(times.x.array[: V.dofmap.index_map.size_local], "nodes", V.mesh.comm)
    _check_foot_threshold(ode, conf.foot)
    foot = ExponentialFoot(
        A=conf.foot.A,
        tau_F=ms(conf.foot.tau_F),
        V_th=conf.foot.V_th,
        duration=ms(conf.foot.duration),
    )
    period = None if conf.period is None else ms(conf.period)
    return FootCurrentODESolver(ode, times, foot, period=period)
