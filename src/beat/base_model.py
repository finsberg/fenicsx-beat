from __future__ import annotations

import abc
import itertools
import logging
from enum import Enum, auto
from typing import (
    Any,
    Callable,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Union,
    cast,
)

from petsc4py import PETSc

import basix
import dolfinx
import dolfinx.fem.petsc
import ufl
from packaging.version import Version
from ufl.core.expr import Expr

from .stimulation import Stimulus
from .telemetry import BaseMonitor, NullMonitor
from .utils import time_steps

logger = logging.getLogger(__name__)
_dolfinx_version = Version(dolfinx.__version__)


# A single-field model assembles one form per side; a model with several coupled fields
# assembles them blocked, which is the shape dolfinx' blocked assembly takes.
_BilinearForm = Union[ufl.Form, Sequence[Sequence[Optional[ufl.Form]]]]
_LinearForm = Union[ufl.Form, Sequence[ufl.Form]]


class Status(str, Enum):
    OK = auto()
    NOT_CONVERGING = auto()


class Results(NamedTuple):
    state: dolfinx.fem.Function | Sequence[dolfinx.fem.Function]
    status: Status


def _transform_I_s(
    I_s: Stimulus | Sequence[Stimulus] | ufl.core.expr.Expr | None,
    dZ: ufl.Measure,
) -> list[Stimulus]:
    if I_s is None:
        return [Stimulus(expr=ufl.zero(), dZ=dZ)]
    if isinstance(I_s, Stimulus):
        return [I_s]
    if isinstance(I_s, ufl.core.expr.Expr):
        return [Stimulus(expr=I_s, dZ=dZ)]

    # FIXME: Might need more checks here
    return list(I_s)


def _mass_lumping_weight(mesh: dolfinx.mesh.Mesh) -> dolfinx.fem.Function:
    """Per cell and vertex, the exact integral of the vertex's P1 basis function over the cell
    divided by its vertex-rule value: the weight that makes the vertex-rule mass matrix the
    row-sum lumped one on cells whose Jacobian is not constant.

    A discontinuous P1 function holds one value per cell and vertex, and its basis function
    there is the continuous one restricted to the cell, so both integrals are its assembled
    load vector, with the default and with the vertex quadrature rule.
    """
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))
    q = ufl.TestFunction(Q)
    dx_vertex = ufl.dx(domain=mesh, metadata={"quadrature_rule": "vertex", "quadrature_degree": 1})
    exact = dolfinx.fem.assemble_vector(dolfinx.fem.form(q * ufl.dx))
    vertex_rule = dolfinx.fem.assemble_vector(dolfinx.fem.form(q * dx_vertex))
    weight = dolfinx.fem.Function(Q, name="mass_lumping_weight")
    # Assembly only visits owned cells; the ghost cells' entries come from their owners
    owned = Q.dofmap.index_map.size_local * Q.dofmap.index_map_bs
    weight.x.array[:owned] = exact.array[:owned] / vertex_rule.array[:owned]
    weight.x.scatter_forward()
    return weight


def _has_external_package(name: str) -> bool:
    """Whether PETSc was built with the external package ``name``."""
    return bool(PETSc.Sys.hasExternalPackage(name))


def _check_hypre(petsc_options: Mapping[str, Any]) -> None:
    """Refuse hypre options when PETSc has no hypre, at construction rather than at the
    first solve.

    PETSc builds without hypre exist (complex builds, some conda builds), and
    :class:`beat.MonodomainModel` asks for hypre's BoomerAMG by default.
    """
    if petsc_options.get("pc_type") != "hypre" or _has_external_package("hypre"):
        return
    raise RuntimeError(
        'The PETSc options ask for pc_type = "hypre", but this PETSc was built without '
        "hypre. Use the direct solver (MUMPS LU) instead: pass "
        'params={"petsc_options": MonodomainModel.default_parameters("direct")'
        '["petsc_options"]} to the model, or, on the command line, set '
        'solver.pde.linear_solver = "direct".',
    )


#: Each PDE solver gets its own PETSc options prefix (see :func:`_options_prefix`)
_prefixes = itertools.count()


def _options_prefix(name: str) -> str:
    """A PETSc options prefix that no other solver in this process uses.

    dolfinx's ``LinearProblem`` (0.11) leaves its options in PETSc's global database under its
    prefix. With one prefix shared by every model, a model built later would read the options
    of an earlier one that its own do not set (after the CG default, an LU model would inherit
    ``ksp_initial_guess_nonzero``, which ``preonly`` refuses). With a prefix per instance, the
    options stay where they are, so those read only at the first solve (MUMPS's
    ``mat_mumps_icntl_*``, say) still reach this solver, and no other.
    """
    return f"{name}_{next(_prefixes)}_"


def _converged_reason(reason: int) -> str:
    """PETSc's name of a KSP converged reason, e.g. ``DIVERGED_MAX_IT`` for -3."""
    for name in dir(PETSc.KSP.ConvergedReason):
        if not name.startswith("_") and getattr(PETSc.KSP.ConvergedReason, name) == reason:
            return f"{name} ({reason})"
    return str(reason)


class BaseModel:
    """
    Base class for models.

    Parameters
    ----------
    time : dolfinx.fem.Constant
        The current time
    mesh : dolfinx.mesh.Mesh
        The mesh
    dx : ufl.Measure, optional
        The measure for the spatial domain, by default None
    params : dict, optional
        Parameters for the model, by default None
    I_s : Stimulus | Sequence[Stimulus] | ufl.core.expr.Expr, optional
        The stimulus, by default None
    bcs : Callable[[BaseModel], Sequence[dolfinx.fem.DirichletBC]], optional
        Factory returning the Dirichlet boundary conditions, by default None (natural
        boundary conditions). It is called once the state space exists and is handed the
        model, because a boundary condition is only honoured on the very function space
        object the model built -- one constructed separately on the same mesh and element
        is silently ignored during assembly.
    jit_options : dict, optional
        JIT options, by default None
    form_compiler_options : dict, optional
        Form compiler options, by default None
    petsc_options : dict, optional
        PETSc options, by default None

    Notes
    -----
    The system matrix (and :class:`beat.MonodomainModel`'s right-hand-side matrix) is
    assembled at construction, when the time step changes, in :meth:`load_restart_metadata`
    and in :meth:`update_matrix`, and nowhere else. A coefficient changed in place (the
    conductivity, say) does not reach these matrices until then, which keep the old value.
    The parts assembled every step -- :class:`beat.BidomainModel`'s right-hand side, and
    :class:`beat.MonodomainModel`'s with ``rhs_matrix`` False -- read the new value at once, so
    a step in between mixes the two. Call :meth:`update_matrix` as soon as a coefficient
    changes.

    """

    def __init__(
        self,
        time: dolfinx.fem.Constant,
        mesh: dolfinx.mesh.Mesh,
        dx: ufl.Measure | None = None,
        params: dict[str, Any] | None = None,
        I_s: Stimulus | Sequence[Stimulus] | ufl.core.expr.Expr | None = None,
        bcs: Callable[[BaseModel], Sequence[dolfinx.fem.DirichletBC]] | None = None,
        monitor: BaseMonitor | None = None,
        **kwargs: Any,
    ) -> None:
        # Warn about unused kwargs
        if kwargs:
            logger.warning(
                "Unused keyword arguments: %s",
                ", ".join(f"{k}={v}" for k, v in kwargs.items()),
            )

        self._mesh = mesh
        self.time = time
        self.dx = dx or ufl.dx(domain=mesh)
        self.monitor = monitor or NullMonitor()

        if bcs is not None and not callable(bcs):
            raise TypeError(
                "'bcs' must be a callable taking the model and returning the boundary "
                "conditions. A DirichletBC only applies to the function space object it "
                "was built on, and the model builds its own, so the conditions cannot be "
                "constructed before the model exists.",
            )
        self._bcs_factory = bcs

        self.parameters = type(self).default_parameters()
        if params is not None:
            # Keys that no default covers are read by nothing, so a caller that passes one
            # believes it configures something and it does not. Warn as we do for kwargs.
            unknown = set(params) - set(self.parameters)
            if unknown:
                logger.warning(
                    "Unknown parameters: %s",
                    ", ".join(f"{k}={params[k]}" for k in sorted(unknown)),
                )
            self.parameters.update(params)

        self._I_s = _transform_I_s(I_s, dZ=self.dx)

        self._setup_state_space()
        self._mass_lumping_weight: dolfinx.fem.Function | None = None
        self.bcs = list(self._bcs_factory(self)) if self._bcs_factory is not None else []

        self._timestep = dolfinx.fem.Constant(mesh, self.parameters["default_timestep"])

        self._setup_solver()
        self._assemble_matrix()

    @property
    def mesh(self) -> dolfinx.mesh.Mesh:
        """The mesh the model is discretized on."""
        return self._mesh

    @abc.abstractmethod
    def _setup_state_space(self) -> None: ...

    @property
    @abc.abstractmethod
    def state(self) -> dolfinx.fem.Function | Sequence[dolfinx.fem.Function]: ...

    @abc.abstractmethod
    def assign_previous(self) -> None: ...

    def _setup_solver(self) -> None:
        """Build the linear problem the time stepping reuses every step.

        Subclasses whose :meth:`variational_forms` returns something other than a pair of
        scalar forms -- nested lists for a blocked system, say -- override this.
        """
        _check_hypre(self.parameters["petsc_options"])
        a, L = self.variational_forms(self._timestep)

        kwargs: dict[str, Any] = {}
        if _dolfinx_version >= Version("0.10"):
            kwargs["petsc_options_prefix"] = _options_prefix("beat_base_model")

        # The forms and state span both the single-field and the blocked shape, which
        # dolfinx's annotations cannot be resolved against statically, and blocked forms may
        # contain ``None`` blocks, which they do not admit either.
        self._solver: dolfinx.fem.petsc.LinearProblem = dolfinx.fem.petsc.LinearProblem(
            cast(Any, a),
            cast(Any, L),
            u=cast(Any, self.state),
            bcs=self.bcs,
            form_compiler_options=self.parameters["form_compiler_options"],
            jit_options=self.parameters["jit_options"],
            petsc_options=self.parameters["petsc_options"],
            **kwargs,
        )

    @staticmethod
    def default_parameters(
        solver_type: Literal["iterative", "direct"] = "direct",
    ) -> dict[str, Any]:
        """The default parameters of the model.

        Parameters
        ----------
        solver_type : {"iterative", "direct"}, optional
            The linear solver in ``petsc_options``, by default "direct".
            ``"direct"`` is MUMPS LU (``ksp_type`` "preonly", ``pc_type`` "lu"), which
            applies to any system. ``"iterative"`` is CG preconditioned by hypre's
            BoomerAMG, with ``ksp_rtol`` 1e-8 and the previous solution as the initial
            guess (``ksp_initial_guess_nonzero``). It needs a symmetric positive definite
            system and a PETSc built with hypre; PETSc's default ``ksp_rtol``, 1e-5, is too
            loose for activation times. :class:`beat.MonodomainModel` defaults to
            ``"iterative"``; this base class keeps ``"direct"``, so a subclass whose system
            is not symmetric positive definite is not handed to CG.
        """
        if solver_type == "iterative":
            petsc_options = {
                "ksp_type": "cg",
                "pc_type": "hypre",
                "pc_hypre_type": "boomeramg",
                # PETSc's default, 1e-5, is too loose: it moves activation times visibly.
                "ksp_rtol": 1e-8,
                # Start from the previous potential, which is close to the new one.
                "ksp_initial_guess_nonzero": True,
            }
        else:
            petsc_options = {
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
            }
        return {
            "theta": 0.5,
            "degree": 1,
            "family": "Lagrange",
            # Row-sum lumping of the mass term only; see BaseModel._mass
            "lump_mass": False,
            "default_timestep": 1.0,
            "jit_options": {},
            "form_compiler_options": {},
            "petsc_options": petsc_options,
            "log_timings": False,
            "timing_log_frequency": 1,
        }

    @abc.abstractmethod
    def variational_forms(
        self,
        dt: Expr | float,
    ) -> tuple[_BilinearForm, _LinearForm]:
        """Create the variational forms corresponding to the given
        discretization of the given system of equations.

        Parameters
        ----------
        dt : Expr | float
            The time step

        Returns
        -------
        tuple[_BilinearForm, _LinearForm]
            The bilinear and linear form. A model with several coupled fields returns
            these blocked, as a nested list of forms and a list of forms respectively.

        """
        ...

    def restart_metadata(self) -> dict[str, float]:
        """The model's own state beyond its fields: the time step its matrix was assembled for.

        The matrix is kept while dt stays within 1e-12 of this, so a restarted run only
        reproduces the uninterrupted one bit for bit if it assembles at the same time step.
        """
        return {"timestep": float(self._timestep.value)}

    def load_restart_metadata(self, data: Mapping[str, Any]) -> None:
        """Restore what :meth:`restart_metadata` returned, re-assembling the matrix.

        The matrix is assembled from the coefficients' values at the time of the call. A
        coefficient that changed during the run (see :meth:`update_matrix`) must therefore be
        restored to its value at the checkpoint before this is called, i.e. before
        :meth:`beat.SplittingSolver.load_restart`, which calls it; no :meth:`update_matrix`
        is needed afterwards, since this method reassembles.
        """
        self._timestep.value = data["timestep"]
        self._assemble_matrix()

    def update_matrix(self) -> None:
        """Reassemble the system matrix now, from the current values of its coefficients.

        This is the system matrix and, for :class:`beat.MonodomainModel`, the right-hand-side
        matrix too, from the current values of the coefficients in the conductivities
        and the capacitance ``C_m``. The preconditioner is set up again at the next solve
        (unless ``ksp_reuse_preconditioner`` is set). Otherwise the matrices are reassembled
        only at construction, when the time step changes and in :meth:`load_restart_metadata`,
        so without this call they keep a coefficient's old value, while the parts assembled
        every step (:class:`beat.BidomainModel`'s right-hand side, and
        :class:`beat.MonodomainModel`'s with ``rhs_matrix`` False) read the new one at once.
        Call it as soon as a coefficient changes. :class:`beat.IrksomeMonodomainModel`
        assembles every step and needs no call.
        The time is recorded under ``"pde_update_matrices"``, as for a change of time step.
        """
        with self.monitor.track_time("pde_update_matrices"):
            self._assemble_matrix()

    def _assemble_matrix(self) -> None:
        """(Re-)assemble the system matrix."""
        # The compiled form spans both the single-field and the blocked shape, which the
        # assembly overloads cannot be resolved against statically.
        A, a = self._solver.A, cast(Any, self._solver.a)
        A.zeroEntries()
        dolfinx.fem.petsc.assemble_matrix(A, a, bcs=self.bcs)  # type: ignore[arg-type, misc]
        A.assemble()

    def _assemble_rhs(self) -> None:
        """(Re-)assemble the right-hand side vector."""
        b, a = self._solver.b, cast(Any, self._solver.a)
        with b.localForm() as b_loc:
            b_loc.set(0)
        dolfinx.fem.petsc.assemble_vector(b, self._solver.L)  # type: ignore[arg-type]
        # Move the Dirichlet columns of the matrix over to the right-hand side before the
        # ghost contributions are summed, then overwrite the constrained rows afterwards.
        dolfinx.fem.petsc.apply_lifting(b, [a], bcs=[self.bcs])
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)  # type: ignore[arg-type]
        dolfinx.fem.petsc.set_bc(b, self.bcs)

    def _solve_linear_system(self) -> None:
        """Solve the assembled system into the state vector."""
        state = self.state
        assert isinstance(
            state,
            dolfinx.fem.Function,
        ), "A model whose state is several fields must override _solve_linear_system"
        self._solver.solver.solve(self._solver.b, state.x.petsc_vec)

    def _scatter_forward(self) -> None:
        """Update the ghost values of every field the state is made of."""
        for function in self._state_functions():
            function.x.scatter_forward()

    def _state_functions(self) -> Sequence[dolfinx.fem.Function]:
        """The state as a sequence, whether it is one field or several."""
        state = self.state
        if isinstance(state, dolfinx.fem.Function):
            return (state,)
        return state

    def step(self, interval):
        """Perform a single time step.

        The system matrix is reassembled only if the time step differs from the last one by
        more than 1e-12. A coefficient changed in place reaches the matrices only at the next
        change of time step or after :meth:`update_matrix`, while the parts assembled every
        step read it at once (see the class's notes), so call :meth:`update_matrix` as soon as
        it changes.

        Parameters
        ----------
        interval : tuple[float, float]
            The time interval (T0, T)
        """
        t0, t1 = interval
        dt = t1 - t0
        theta = self.parameters["theta"]
        t = t0 + theta * dt

        with self.monitor.track_time("pde_total_step"):
            with self.monitor.track_time("pde_set_time"):
                self.time.value = t

            timestep_unchanged = abs(dt - float(self._timestep)) < 1.0e-12

            if not timestep_unchanged:
                self._timestep.value = dt
                with self.monitor.track_time("pde_update_matrices"):
                    self._assemble_matrix()

            with self.monitor.track_time("pde_update_rhs"):
                self._assemble_rhs()

            with self.monitor.track_time("pde_linear_solve"):
                self._solve_linear_system()

            # Record solver metrics
            ksp = self._solver.solver
            self.monitor.record_ksp(ksp)
            if ksp.getConvergedReason() < 0:
                logger.warning(
                    "The linear solver did not converge in the step to t = %g: reason %s "
                    "after %d iterations",
                    t1,
                    _converged_reason(ksp.getConvergedReason()),
                    ksp.getIterationNumber(),
                )

            with self.monitor.track_time("pde_scatter_forward"):
                self._scatter_forward()

    def _mass(self, u: Expr, w: ufl.Argument) -> ufl.Form:
        """The mass term ``u * w * dx``, row-sum lumped if the parameter ``lump_mass`` is set.

        Lumping replaces the consistent mass matrix by the diagonal matrix of its row sums. The
        mass term is then integrated with the vertex quadrature rule, which gives exactly that
        on straight simplices. On other cells -- curved (higher-order geometry) or
        non-affine quadrilaterals and hexahedra -- the Jacobian varies within the cell and the
        vertex rule alone is off by a relative O(h). There the integrand is weighted, per cell
        and vertex, by the ratio of the exact integral of that vertex's basis function to its
        vertex-rule value, so the diagonal is the row sums on any geometry.

        Only P1 Lagrange is supported: row-sum lumping of higher-degree elements gives zero or
        negative diagonal entries.
        """
        if not self.parameters["lump_mass"]:
            return u * w * self.dx

        # A basix element: newer ufl types ufl_element() as its abstract base
        element = cast("basix.ufl._ElementBase", w.ufl_function_space().ufl_element())
        if (
            element.element_family != basix.ElementFamily.P
            or element.discontinuous
            or element.degree != 1
        ):
            raise ValueError(
                "lump_mass is only supported for degree 1 (continuous) Lagrange elements, "
                f"got family={self.parameters['family']!r}, degree={self.parameters['degree']}",
            )

        metadata = {**self.dx.metadata(), "quadrature_rule": "vertex", "quadrature_degree": 1}
        dx_vertex = self.dx.reconstruct(metadata=metadata)

        domain = self._mesh.ufl_domain()
        assert domain is not None
        affine = (
            domain.ufl_cell().is_simplex
            and domain.ufl_coordinate_element().embedded_superdegree == 1
        )
        if affine:
            return u * w * dx_vertex
        if self._mass_lumping_weight is None:
            self._mass_lumping_weight = _mass_lumping_weight(self._mesh)
        return self._mass_lumping_weight * u * w * dx_vertex

    def _G_stim(self, w):
        return sum([i.expr * w * i.dz for i in self._I_s])

    def solve(
        self,
        interval: tuple[float, float],
        dt: float | None = None,
    ) -> Results:
        """
        Solve on the given time interval.

        Parameters
        ----------
        interval : tuple[float, float]
            The time interval (T0, T)
        dt : float, optional
            The time step, by default None

        Returns
        -------
        Results
            The results of the solution

        Raises
        ------
        ValueError
            If ``dt`` is not positive or is longer than the interval.

        """

        for i, (t0, t1) in enumerate(time_steps(interval, dt)):
            if i > 0:
                self.assign_previous()
            logger.info("Solving on t = (%g, %g)" % (t0, t1))
            self.step((t0, t1))
            # The loop that drives the steps counts them (SplittingSolver.step does when the PDE
            # is part of a splitting), so a monitor shared with a SplittingSolver counts each once
            self.monitor.advance_step(t0, t1)
        return Results(state=self.state, status=Status.OK)
