# Changelog

Notable changes to fenicsx-beat. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). It starts after 0.16.1; earlier
releases are not listed.

## Unreleased

### Added

- `BaseModel.update_matrix()` reassembles a PDE model's system matrix (and
  `MonodomainModel`'s right-hand-side matrix) from the current values of its coefficients, the
  conductivities and the capacitance; the preconditioner is set up again at the next solve. It is
  timed as `pde_update_matrices`, as a change of time step is. Otherwise the matrices are
  assembled only at construction, when the time step changes and on a restart, while the parts
  assembled every step (`BidomainModel`'s right-hand side, and `MonodomainModel`'s with
  `rhs_matrix` False) read a changed coefficient at once, so call it as soon as a coefficient
  changes. On `BidomainModel` it also solves the old extracellular potential again from the
  old transmembrane potential before the next step, as before the first one, so that it
  satisfies the elliptic equation with the new conductivities. On a restart, restore the
  coefficients to their values at the checkpoint before `SplittingSolver.load_restart`, which
  reassembles when given the PDE's metadata (`metadata["pde"]`); no call is needed after it
  (without that metadata, call it after).

### Changed

- The `docs` extra (and so `dev` and `all`) no longer installs `dolfinx-external-operator`, which
  does not support dolfinx 0.12 yet. CI no longer installs it either, so its tests skip, and the
  documentation shows the two external-operator demos without running them. Install it yourself
  with `fenicsx-beat[external_operator]` on dolfinx 0.11.

## 0.17.0 (2026-12-08)

### Changed

- `beat.MonodomainModel` solves its PDE by conjugate gradients preconditioned by hypre's
  BoomerAMG by default, in place of an LU factorization (MUMPS):
  `MonodomainModel.default_parameters()` is now
  `{"ksp_type": "cg", "pc_type": "hypre", "pc_hypre_type": "boomeramg", "ksp_rtol": 1e-8,
  "ksp_initial_guess_nonzero": True}`. On a biventricular EP mesh of 207 657 vertices a step took
  five CG iterations and was faster than LU (43 against 52 ms); on one of 28 629 vertices
  activation times moved by at most 2.7e-4 ms, and on the test slab by 1.1e-6 ms. `ksp_rtol` is 1e-8 because PETSc's default,
  1e-5, is too loose for activation times.
- On the command line, `solver.pde.linear_solver` defaults to `"iterative"` for the theta PDE.
  The Irksome PDE keeps `"direct"`.
- `beat.BaseModel`, `beat.BidomainModel` and `beat.IrksomeMonodomainModel` keep LU: the
  bidomain's blocked system with a zero-mean multiplier is indefinite, and a multi-stage Irksome
  tableau gives a non-symmetric system, neither of which CG can solve.
- A PETSc built without hypre is refused when the model is built (`RuntimeError`), rather than at
  the first solve; the message names both ways back to LU.
- `linear_solver` is part of the physics hash, so a run started with beat <= 0.16 that relied on
  the default cannot be restarted, or post-processed with `beat post`, by a config that relies on
  the new one. beat refuses and names the key to add: `linear_solver = "direct"` under
  `[solver.pde]` (or `--set solver.pde.linear_solver="direct"`).
- To get LU back: in Python, pass
  `params={"petsc_options": MonodomainModel.default_parameters("direct")["petsc_options"]}`;
  on the command line, set `linear_solver = "direct"` under `[solver.pde]`.
- A `[solver.pde]` table with no `type` is the theta PDE, so
  `--set solver.pde.linear_solver="direct"` works on its own.

- On the command line, `solver.petsc_options` (and `--petsc-options`) that choose a `ksp_type`
  other than the default's no longer inherit the default's `ksp_initial_guess_nonzero`, and
  those that choose another `pc_type` no longer inherit `pc_hypre_type` or
  `pc_factor_mat_solver_type`, unless they set them too. So
  `{ ksp_type = "preonly", pc_type = "jacobi" }` for explicit diffusion works over the iterative
  default. Repeating the default's own type keeps them: `ksp_type = "cg"` with another
  `ksp_rtol` keeps the warm start.
- On the command line, a `pc_type` of `"lu"` or `"cholesky"` uses MUMPS unless
  `pc_factor_mat_solver_type` is set, as the direct default does, so
  `--petsc-options "-ksp_type preonly -pc_type lu"` runs in parallel over the iterative default
  (PETSc's own LU cannot factor a matrix distributed over several ranks).
- A linear solve in a PDE model's step that does not converge is logged as a warning, with
  PETSc's reason and the iteration count.

### Fixed

- Each PDE model (`MonodomainModel`, `BidomainModel` and `IrksomeMonodomainModel`) gives its
  linear solver a PETSc options prefix of its own, so one model's options cannot reach another
  model's solver. Before, every model of a class shared one prefix, and the options dolfinx leaves
  in PETSc's database under it were read by the next model built. Other solvers in beat (the
  ECG, `utils.expand_layer*`, the Irksome ODE solver) are unchanged.
