from __future__ import annotations

import logging
from typing import Any, Literal, Sequence, cast

from petsc4py import PETSc

import basix
import dolfinx
import dolfinx.fem.petsc
import ufl
from ufl.algorithms.analysis import extract_coefficients, extract_constants
from ufl.core.expr import Expr

from .base_model import BaseModel
from .stimulation import Stimulus

logger = logging.getLogger(__name__)


class MonodomainModel(BaseModel):
    r"""Solve

    .. math::

        \frac{\partial V}{\partial t} -
        \nabla \cdot \left( M \nabla V \right) - I_{\mathrm{stim}} = 0

    The right-hand side is affine in the previous potential, :math:`L = B v_{n} + L_0`,
    where :math:`B` holds the mass and the explicit part of the diffusion and :math:`L_0`
    the stimulus. With the parameter ``rhs_matrix`` (default True), :math:`B` is assembled
    together with the system matrix, and every step assembles only :math:`L_0` and adds the
    product :math:`B v_{n}`. Like the system matrix, :math:`B` therefore sees a change of the
    conductivity or the capacitance only through :meth:`update_matrix` (or a change of the
    time step); at ``theta`` 0 (explicit diffusion) they enter only :math:`B`, which is then
    still used. Set ``rhs_matrix`` to False to assemble the whole right-hand side every step;
    this is also done, with a warning, when the right-hand side is not affine in
    :math:`v_{n}` or :math:`B` depends on data the system matrix does not, other than the
    conductivity, the capacitance and the time step (e.g. a stimulus linear in :math:`v_{n}`
    that varies in time).

    With the parameter ``lump_mass`` (default False) the mass term uses the lumped mass matrix,
    the diagonal matrix of the consistent one's row sums, as openCARP and CARPentry do by
    default; diffusion and stimulus are integrated as before. The mass term is lumped the same
    way in the system matrix and on the right-hand side, with or without ``rhs_matrix``.
    With theta > 0 the system matrix keeps the sparsity of the diffusion operator, so lumping
    barely changes the cost per step; its use there is to reproduce lumped-mass setups like for
    like. With theta = 0 (explicit diffusion) the system matrix is the lumped mass matrix,
    diagonal, so a Jacobi solve (``ksp_type`` "preonly", ``pc_type`` "jacobi") is exact, and the
    time step limit of explicit diffusion is about five times larger than with the consistent
    mass matrix. The default, the consistent mass matrix, is more accurate on coarse meshes: with
    lumping, activation is later there (Niederer et al. 2011, "Verification of cardiac tissue
    electrophysiology simulators using an N-version benchmark", Phil. Trans. R. Soc. A
    369:4331-4351, doi:10.1098/rsta.2011.0139, Section 6).
    Only P1 Lagrange is supported, on straight or curved cells; other elements raise a
    ``ValueError``.

    The linear system is solved by default with CG preconditioned by hypre's BoomerAMG, with
    ``ksp_rtol`` 1e-8 and the previous potential as the initial guess
    (``default_parameters("iterative")``); the system matrix is symmetric positive definite.
    On a biventricular EP mesh of 207 657 vertices this took five iterations per step and was
    faster than MUMPS LU (43 against 52 ms a step, and 0.78 against 2.78 s when the time
    step changes), and on one of 28 629 vertices its activation times were within 2.7e-4 ms
    of LU's. PETSc's default ``ksp_rtol``, 1e-5, is a trap: with a warm start it moved
    activation times by 0.14 ms there. A PETSc built without hypre is refused at
    construction; pass
    ``params={"petsc_options": MonodomainModel.default_parameters("direct")["petsc_options"]}``
    for MUMPS LU, which was the default before beat 0.17.

    """

    def __init__(
        self,
        time: dolfinx.fem.Constant,
        mesh: dolfinx.mesh.Mesh,
        M: ufl.Coefficient | float,
        I_s: Stimulus | Sequence[Stimulus] | ufl.core.expr.Expr | None = None,
        params=None,
        C_m: float = 1.0,
        dx: ufl.Measure | None = None,
        **kwargs,
    ) -> None:
        self._M = M
        self.C_m = dolfinx.fem.Constant(mesh, C_m)
        super().__init__(mesh=mesh, time=time, params=params, I_s=I_s, dx=dx, **kwargs)

    @staticmethod
    def default_parameters(
        solver_type: Literal["iterative", "direct"] = "iterative",
    ) -> dict[str, Any]:
        """The default parameters, by default with CG + BoomerAMG as the linear solver.

        See :meth:`beat.base_model.BaseModel.default_parameters` for ``solver_type``; pass
        ``"direct"`` for MUMPS LU.
        """
        parameters = BaseModel.default_parameters(solver_type)
        parameters["rhs_matrix"] = True
        return parameters

    def _setup_state_space(self) -> None:
        # Set-up function spaces
        k = self.parameters["degree"]
        family = self.parameters["family"]

        element = basix.ufl.element(family=family, cell=self._mesh.basix_cell(), degree=k)

        self.V = dolfinx.fem.functionspace(self._mesh, element)

        # Set-up solution fields:
        self.v_ = dolfinx.fem.Function(self.V, name="v_")
        self._state = dolfinx.fem.Function(self.V, name="v")

    @property
    def v(self) -> dolfinx.fem.Function:
        """The transmembrane potential."""
        return self._state

    @property
    def state(self) -> dolfinx.fem.Function:
        """The transmembrane potential.

        Kept for compatibility; :attr:`v` says the same thing by name and is preferred.
        """
        return self._state

    def assign_previous(self):
        self.v_.x.array[:] = self.state.x.array[:]

    def variational_forms(self, dt: Expr | float) -> tuple[ufl.Form, ufl.Form]:
        """Create the variational forms corresponding to the given
        discretization of the given system of equations.

        Parameters
        ----------
        dt : float
            Time step size

        Returns
        -------
        tuple[ufl.Form, ufl.Form]
            The variational form and the precondition

        """
        theta = self.parameters["theta"]

        # Define variational formulation
        v = ufl.TrialFunction(self.V)
        w = ufl.TestFunction(self.V)

        # # Set-up variational problem
        Dt_v_dt = v - self.v_
        v_mid = theta * v + (1.0 - theta) * self.v_

        theta_parabolic = ufl.inner(self._M * ufl.grad(v_mid), ufl.grad(w))

        G = (
            self.C_m * self._mass(Dt_v_dt, w)
            + dt * theta_parabolic * self.dx
            - dt * self._G_stim(w)
        )
        a, L = ufl.system(G)

        return a, L

    def _setup_solver(self) -> None:
        super()._setup_solver()
        self._rhs_B: tuple[dolfinx.fem.Form, PETSc.Mat] | None = None
        self._rhs_L0: dolfinx.fem.Form | None = None
        if not self.parameters["rhs_matrix"]:
            return

        a, L = self.variational_forms(self._timestep)
        B = ufl.algorithms.expand_derivatives(
            ufl.derivative(L, self.v_, ufl.TrialFunction(self.V)),
        )
        dB = ufl.algorithms.expand_derivatives(ufl.derivative(B, self.v_))
        # A form goes in, so a form comes out: a ZeroBaseForm when the derivative vanishes
        assert isinstance(B, (ufl.Form, ufl.ZeroBaseForm))
        assert isinstance(dB, (ufl.Form, ufl.ZeroBaseForm))
        if not dB.empty():
            logger.warning("The right-hand side is not affine in v_; assembling it every step")
            return
        # B is only re-assembled with the system matrix, so it may depend on nothing the
        # system matrix does not, beyond the conductivity and the capacitance, which only
        # change through update_matrix(), and the time step, whose change re-assembles both.
        # At theta = 0 the diffusion is only in B, so these are not in the system matrix. A
        # stimulus linear in v_ ends up in B too, and may depend on the time or on a field that
        # changes between steps.
        fixed = [a, self.C_m, self._timestep]
        if isinstance(self._M, Expr):
            fixed.append(self._M)
        if not (
            set(extract_coefficients(B)) <= {c for f in fixed for c in extract_coefficients(f)}
            and set(extract_constants(B)) <= {c for f in fixed for c in extract_constants(f)}
        ):
            logger.warning(
                "The right-hand side matrix depends on data the system matrix does not; "
                "assembling the right-hand side every step",
            )
            return
        L0 = ufl.replace(L, {self.v_: ufl.zero()})

        options = {
            "form_compiler_options": self.parameters["form_compiler_options"],
            "jit_options": self.parameters["jit_options"],
        }
        B_form = dolfinx.fem.form(B, **options)
        self._rhs_B = (B_form, dolfinx.fem.petsc.create_matrix(B_form))
        # Without a stimulus nothing is left of the right-hand side but B v_
        if not L0.empty():
            self._rhs_L0 = dolfinx.fem.form(L0, **options)

    def _assemble_matrix(self) -> None:
        super()._assemble_matrix()
        if self._rhs_B is not None:
            # Without boundary conditions: the constrained rows are overwritten in the
            # right-hand side, and the constrained columns act on v_ as in the assembled form
            B_form, B = self._rhs_B
            B.zeroEntries()
            dolfinx.fem.petsc.assemble_matrix(B, B_form)  # type: ignore[arg-type]
            B.assemble()

    def _assemble_rhs(self) -> None:
        if self._rhs_B is None:
            super()._assemble_rhs()
            return
        b, a = self._solver.b, cast(Any, self._solver.a)
        with b.localForm() as b_loc:
            b_loc.set(0)
        if self._rhs_L0 is not None:
            dolfinx.fem.petsc.assemble_vector(b, self._rhs_L0)  # type: ignore[arg-type]
        dolfinx.fem.petsc.apply_lifting(b, [a], bcs=[self.bcs])
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)  # type: ignore[arg-type]
        # b += B v_, on the owned entries, once the ghost contributions are summed
        self._rhs_B[1].multAdd(self.v_.x.petsc_vec, b, b)
        dolfinx.fem.petsc.set_bc(b, self.bcs)
