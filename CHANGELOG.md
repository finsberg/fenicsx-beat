# Changelog

Notable changes to fenicsx-beat. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). It starts after 0.16.1; earlier
releases are not listed.

## Unreleased

### Changed

- `beat.MonodomainModel` solves its PDE by conjugate gradients preconditioned by hypre's
  BoomerAMG by default, in place of an LU factorization (MUMPS):
  `MonodomainModel.default_parameters()` is now
  `{"ksp_type": "cg", "pc_type": "hypre", "pc_hypre_type": "boomeramg", "ksp_rtol": 1e-8,
  "ksp_initial_guess_nonzero": True}`. With the warm start a step takes about five CG iterations,
  faster than LU on a large mesh; activation times moved by at most 2.7e-4 ms on a fine
  biventricular mesh and 1.1e-6 ms on the test slab. `ksp_rtol` is 1e-8 because PETSc's default,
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

### Fixed

- The PETSc options that dolfinx's `LinearProblem` and `NonlinearProblem` leave in PETSc's
  options database are removed after each problem is built, so they no longer leak into the next
  problem with the same prefix.
