# # Niederer benchmark
#
# The Niederer benchmark {cite}`niederer2011verification` is the standard cross-code test for
# monodomain solvers. Eleven codes solved the same problem: a $20 \times 7 \times 3$ mm slab of
# tissue with fibres along its long axis, the ten Tusscher–Panfilov 2006 epicardial cell model, and
# a stimulus in a $1.5$ mm cube at one corner. The quantity compared is the *activation time*, the
# first time the transmembrane potential $v$ crosses $0$ mV, at nine points $P_1, \dots, P_9$ and
# along the diagonal from $P_1$ (the stimulated corner) to $P_8$ (the opposite corner). Each code
# was run at three mesh sizes $\Delta x \in \{0.5, 0.2, 0.1\}$ mm and three time steps
# $\Delta t \in \{0.05, 0.01, 0.005\}$ ms.
#
# The codes agreed at the finest resolution but not at the coarsest. Most of that spread comes from
# one choice, as the paper's discussion points out: whether the finite element mass matrix is
# *lumped* (replaced by a diagonal matrix of its row sums) or kept *consistent*. Lumping slows the
# wave on coarse meshes, so the activation times grow as $\Delta x$ grows. With the consistent
# mass matrix they change much less. Most of the codes in the benchmark lumped the mass matrix, or
# used finite differences, which behave the same way. Only Chaste (code A) and FEniCS/PyCC (code
# H) did not.
#
# `beat` uses the consistent mass matrix by default, and lumps it when the parameter `lump_mass` is
# set. This demo solves the benchmark both ways at one resolution and compares the two with each
# other and with the paper. The tables at the end give the full grid of resolutions.
# See the [mathematical background](../docs/math_background.md) for the monodomain model and the
# notation.

# +
import json
import logging
import os
import time
from pathlib import Path

from mpi4py import MPI

import dolfinx
import gotranx
import matplotlib.pyplot as plt
import numpy as np
import scifem

import beat

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
comm = MPI.COMM_WORLD
# -

# ## Settings
#
# The resolution is set by two environment variables, so that the same script can run any case of
# the benchmark, for example `BEAT_NIEDERER_DX=0.1 BEAT_NIEDERER_DT=0.005 mpirun -n 8 python3
# niederer_benchmark.py`. The default is the coarsest case, which runs in well under a minute in
# serial.

dx = float(os.environ.get("BEAT_NIEDERER_DX", "0.5"))  # mm
dt = float(os.environ.get("BEAT_NIEDERER_DT", "0.05"))  # ms
T_max = 200.0  # ms. Each run stops as soon as the whole slab has activated.

output_dir = Path("results-niederer-benchmark")
if comm.rank == 0:
    output_dir.mkdir(exist_ok=True)

# ## The cell model
#
# The ten Tusscher–Panfilov 2006 epicardial cell model is generated from its `.ode` file with
# `gotranx`, using the second-order Rush–Larsen scheme. The benchmark prescribes the initial
# state (its Table 2), and the stimulus is applied by the PDE, so the cell model's own stimulus is
# switched off.

# +
model_path = Path("tentusscher_panfilov_2006_epi_cell.py")
if comm.rank == 0 and (
    not model_path.is_file() or "def rush_larsen_2" not in model_path.read_text()
):
    ode = gotranx.load_ode(
        Path.cwd() / ".." / "odes" / "tentusscher_panfilov_2006" / "tentusscher_panfilov_2006_epi_cell.ode",
    )
    code = gotranx.cli.gotran2py.get_code(ode, scheme=[gotranx.schemes.Scheme.rush_larsen_2])
    model_path.write_text(code)
comm.barrier()

import tentusscher_panfilov_2006_epi_cell as model

initial_state = model.init_state_values(
    V=-85.23,  # mV
    Xr1=0.00621,
    Xr2=0.4712,
    Xs=0.0095,
    m=0.00172,
    h=0.7444,
    j=0.7045,
    d=3.373e-05,
    f=0.7888,
    f2=0.9755,
    fCass=0.9953,
    s=0.999998,
    r=2.42e-08,
    Ca_i=0.000126,  # mM
    R_prime=0.9073,
    Ca_SR=3.64,  # mM
    Ca_ss=0.00036,  # mM
    Na_i=8.604,  # mM
    K_i=136.89,  # mM
)
cell_parameters = model.init_parameter_values(stim_amplitude=0.0)
# -

# ## The slab and the evaluation points
#
# The slab is meshed in millimetres with tetrahedra of edge `dx`, and the fibres run along the $x$
# axis.

# +
Lx, Ly, Lz = 20.0, 7.0, 3.0  # mm
geo = beat.geometry.get_3D_slab_geometry(comm=comm, Lx=Lx, Ly=Ly, Lz=Lz, dx=dx)
mesh_unit = "mm"

points = {
    "P1": (0.0, 0.0, 0.0),
    "P2": (0.0, Ly, 0.0),
    "P3": (Lx, 0.0, 0.0),
    "P4": (Lx, Ly, 0.0),
    "P5": (0.0, 0.0, Lz),
    "P6": (0.0, Ly, Lz),
    "P7": (Lx, 0.0, Lz),
    "P8": (Lx, Ly, Lz),
    "P9": (Lx / 2, Ly / 2, Lz / 2),
}
# -

# ## Conductivity and stimulus
#
# The benchmark's conductivities (intracellular 0.17 and 0.019 S/m, extracellular 0.62 and 0.24
# S/m, along and across the fibres) are combined into the monodomain conductivity tensor $M$ by the
# harmonic mean. The surface-to-volume ratio is $\chi = 140$ mm$^{-1}$ and the membrane capacitance
# $C_m = 1$ µF/cm$^2$. The stimulus $I_{stim}$ is 50 000 µA/cm$^3$ for 2 ms in the corner cube
# $[0, 1.5]^3$ mm.

# +
conductivities = beat.conductivities.default_conductivities("Niederer")
M = beat.conductivities.define_conductivity_tensor(f0=geo.f0, **conductivities)
C_m = beat.units.ureg.Quantity(1.0, "uF/cm**2").to(f"uF/{mesh_unit}**2").magnitude

S1_marker = 1
L_stim = 1.5  # mm
tol = 1.0e-10


def in_stimulus_cube(x):
    return (x[0] <= L_stim + tol) & (x[1] <= L_stim + tol) & (x[2] <= L_stim + tol)


cells = dolfinx.mesh.locate_entities(geo.mesh, geo.mesh.topology.dim, in_stimulus_cube)
stimulus_tags = dolfinx.mesh.meshtags(
    geo.mesh,
    geo.mesh.topology.dim,
    cells,
    np.full(len(cells), S1_marker, dtype=np.int32),
)
# -

# ## Solving the benchmark
#
# One run builds the monodomain PDE and the cell model, couples them by Strang splitting, and steps
# until every node has activated. We use plain Strang splitting (`merge_half_steps=False`, the
# Python default), since the activation times are read after every step.
#
# The activation times are recorded by `beat.activation.ActivationTracker`. With
# `method="threshold"` it records, at every node, the first upward crossing of the threshold,
# interpolated linearly within the step.
#
# The only difference between the two runs is the PDE parameter `lump_mass`.


def run_benchmark(lump_mass: bool) -> tuple[dolfinx.fem.Function, float]:
    """Solve the benchmark and return the activation times and the wall time"""
    time_constant = dolfinx.fem.Constant(geo.mesh, 0.0)
    I_s = beat.stimulation.define_stimulus(
        mesh=geo.mesh,
        chi=conductivities["chi"],
        time=time_constant,
        subdomain_data=stimulus_tags,
        marker=S1_marker,
        mesh_unit=mesh_unit,
        amplitude=50_000.0,
        duration=2.0,
    )
    params = {
        "petsc_options": {"ksp_type": "cg", "pc_type": "hypre", "pc_hypre_type": "boomeramg"},
        "lump_mass": lump_mass,
    }
    pde = beat.MonodomainModel(
        time=time_constant, mesh=geo.mesh, M=M, I_s=I_s, params=params, C_m=C_m, dx=I_s.dZ,
    )
    ode = beat.odesolver.DolfinODESolver(
        v_ode=dolfinx.fem.Function(dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1))),
        v_pde=pde.state,
        fun=model.rush_larsen_2,
        init_states=initial_state,
        parameters=cell_parameters,
        num_states=len(initial_state),
        v_index=model.state_index("V"),
    )
    solver = beat.SplittingSolver(pde=pde, ode=ode, splitting="strang")
    tracker = beat.activation.ActivationTracker(solver.v, method="threshold", threshold=0.0)

    steps_per_ms = round(1.0 / dt)
    t0 = time.perf_counter()
    for k in range(round(T_max / dt)):
        solver.step((k * dt, (k + 1) * dt))
        tracker.update((k + 1) * dt)
        if (k + 1) % steps_per_ms == 0:
            not_activated = comm.allreduce(int(np.isnan(tracker.t_a.x.array).sum()), op=MPI.SUM)
            if not_activated == 0:
                logger.info(f"t = {(k + 1) * dt:.0f} ms, every node has activated")
                break
            if (k + 1) % (10 * steps_per_ms) == 0:
                logger.info(f"t = {(k + 1) * dt:.0f} ms, {not_activated} nodes not activated yet")
    return tracker.t_a, time.perf_counter() - t0


activation_time = {}
wall_time = {}
for variant in ("consistent", "lumped"):
    activation_time[variant], wall_time[variant] = run_benchmark(lump_mass=variant == "lumped")

# ## Activation times at the nine points
#
# We evaluate the activation times at $P_1, \dots, P_9$, and save them in
# `results-niederer-benchmark/activation_times_dx<dx>_dt<dt>.json`.

# +
at_points = {
    variant: dict(
        zip(
            points,
            scifem.evaluate_function(t_a, np.array(list(points.values()))).ravel().tolist(),
        ),
    )
    for variant, t_a in activation_time.items()
}
if comm.rank == 0:
    header = f"{'':>10s} " + " ".join(f"{p:>7s}" for p in points)
    print(f"Activation times (ms) for dx = {dx} mm, dt = {dt} ms")
    print(header)
    for variant, values in at_points.items():
        print(f"{variant:>10s} " + " ".join(f"{values[p]:7.2f}" for p in points))
    result = {
        "dx_mm": dx,
        "dt_ms": dt,
        "mpi_size": comm.size,
        "activation_time_ms": at_points,
        "wall_time_s": wall_time,
    }
    (output_dir / f"activation_times_dx{dx:g}_dt{dt:g}.json").write_text(
        json.dumps(result, indent=2),
    )
# -

# ## Activation along the diagonal
#
# The paper's Figure 2 plots the activation time along the diagonal from $P_1$ to $P_8$ for every
# code. We draw the same plot for our two runs. The lumped run is the slower of the two, and the
# difference between them grows along the diagonal.

# +
distance = np.linspace(0.0, 1.0, 201)
diagonal = np.outer(distance, np.array(points["P8"]))
length = np.linalg.norm(points["P8"])
along_diagonal = {
    variant: scifem.evaluate_function(t_a, diagonal).ravel()
    for variant, t_a in activation_time.items()
}
if comm.rank == 0:
    fig, ax = plt.subplots(figsize=(6, 4))
    for variant, values in along_diagonal.items():
        ax.plot(distance * length, values, label=f"{variant} mass matrix")
    ax.set_xlabel("Distance from $P_1$ (mm)")
    ax.set_ylabel("Activation time (ms)")
    ax.set_title(f"$\\Delta x$ = {dx} mm, $\\Delta t$ = {dt} ms")
    ax.grid()
    ax.legend()
    fig.savefig(output_dir / "activation_along_diagonal.png", dpi=150)
# -

# The activation times over the whole slab can be inspected in ParaView.

with dolfinx.io.VTXWriter(
    comm,
    output_dir / "activation_times.bp",
    [activation_time["consistent"]],
    engine="BP4",
) as vtx:
    vtx.write(0.0)

# ## Results for the whole benchmark
#
# The tables below were made with this script (beat 0.17.1, 8 MPI processes), one run per row. The
# values are activation times in ms. At P1 the activation time is that of the stimulus, so it is
# about the same in every case.
#
# **Consistent mass matrix** (beat's default):
#
# | $\Delta x$ (mm) | $\Delta t$ (ms) | $P_1$ | $P_2$ | $P_3$ | $P_4$ | $P_5$ | $P_6$ | $P_7$ | $P_8$ | $P_9$ |
# |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
# | 0.5 | 0.05 | 1.21 | 50.85 | 33.85 | 57.93 | 13.97 | 49.34 | 32.97 | 55.76 | 25.58 |
# | 0.5 | 0.01 | 1.21 | 50.75 | 33.75 | 57.75 | 13.93 | 49.22 | 32.87 | 55.60 | 25.46 |
# | 0.5 | 0.005 | 1.21 | 50.69 | 33.74 | 57.63 | 13.91 | 49.13 | 32.87 | 55.52 | 25.36 |
# | 0.2 | 0.05 | 1.22 | 29.06 | 30.98 | 38.48 | 9.31 | 29.36 | 31.01 | 38.25 | 17.78 |
# | 0.2 | 0.01 | 1.22 | 28.97 | 30.85 | 38.31 | 9.27 | 29.28 | 30.88 | 38.08 | 17.70 |
# | 0.2 | 0.005 | 1.22 | 28.95 | 30.84 | 38.29 | 9.26 | 29.27 | 30.88 | 38.07 | 17.70 |
# | 0.1 | 0.05 | 1.22 | 25.45 | 31.15 | 37.70 | 7.98 | 26.05 | 31.61 | 37.82 | 17.79 |
# | 0.1 | 0.01 | 1.22 | 25.36 | 31.01 | 37.53 | 7.95 | 25.95 | 31.48 | 37.65 | 17.71 |
# | 0.1 | 0.005 | 1.22 | 25.36 | 31.00 | 37.53 | 7.94 | 25.95 | 31.47 | 37.65 | 17.71 |
#
# **Lumped mass matrix** (`lump_mass=True`):
#
# | $\Delta x$ (mm) | $\Delta t$ (ms) | $P_1$ | $P_2$ | $P_3$ | $P_4$ | $P_5$ | $P_6$ | $P_7$ | $P_8$ | $P_9$ |
# |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
# | 0.5 | 0.05 | 1.23 | 114.48 | 45.39 | 126.13 | 27.40 | 117.86 | 50.95 | 128.91 | 57.43 |
# | 0.5 | 0.01 | 1.22 | 114.44 | 45.30 | 126.03 | 27.38 | 117.78 | 50.86 | 128.78 | 57.35 |
# | 0.5 | 0.005 | 1.22 | 114.44 | 45.29 | 126.05 | 27.38 | 117.80 | 50.85 | 128.81 | 57.37 |
# | 0.2 | 0.05 | 1.22 | 40.93 | 34.86 | 53.78 | 12.44 | 43.11 | 36.53 | 55.04 | 24.96 |
# | 0.2 | 0.01 | 1.22 | 40.85 | 34.73 | 53.61 | 12.41 | 43.02 | 36.38 | 54.86 | 24.87 |
# | 0.2 | 0.005 | 1.22 | 40.80 | 34.73 | 53.60 | 12.41 | 42.97 | 36.38 | 54.84 | 24.86 |
# | 0.1 | 0.05 | 1.22 | 30.63 | 32.57 | 43.93 | 9.32 | 32.22 | 33.86 | 44.95 | 20.57 |
# | 0.1 | 0.01 | 1.22 | 30.53 | 32.41 | 43.71 | 9.29 | 32.10 | 33.69 | 44.72 | 20.46 |
# | 0.1 | 0.005 | 1.22 | 30.52 | 32.41 | 43.70 | 9.29 | 32.10 | 33.69 | 44.71 | 20.46 |
#
# With the consistent mass matrix the activation time at $P_8$ changes by about 17 ms from
# $\Delta x = 0.5$ to $0.2$ mm, and by less than 0.5 ms from $0.2$ to $0.1$ mm. With the lumped
# mass matrix it changes by about 74 ms and then 10 ms, and is still about 7 ms later than the
# consistent run at $\Delta x = 0.1$ mm. The time step matters much less than the mesh in both
# cases.
#
# The PDE is solved iteratively, so the activation times depend slightly on the number of
# processes. At $\Delta x = 0.5$ mm, $\Delta t = 0.005$ ms, $P_8$ activates at 55.61 ms in serial,
# 55.52 ms on 8 processes and 55.69 ms on 12.
#
# ### Comparison with the paper
#
# The paper gives the activation times as figures, not as numbers. Read off its Figure 2 (the
# diagonal $P_1$–$P_8$ at $\Delta t = 0.005$ ms) by eye, to about 2 ms:
#
# * FEniCS/PyCC (code H), which keeps the consistent mass matrix, reaches $P_8$ at about 57 ms at
#   $\Delta x = 0.5$ mm and about 37 ms at $0.2$ and $0.1$ mm. These are the values of our
#   consistent runs.
# * The codes that lump the mass matrix or use finite differences (B–G and I–K) reach $P_8$ at
#   124–143 ms at $\Delta x = 0.5$ mm, 53–63 ms at $0.2$ mm and 44–49 ms at $0.1$ mm. Our lumped
#   runs are inside these ranges.
# * Chaste (code A) keeps the consistent mass matrix too, but evaluates the ionic current at the
#   quadrature points instead of at the nodes. Its activation time at $P_8$ *decreases* as the mesh
#   is coarsened (to about 35 ms at $\Delta x = 0.5$ mm), unlike every other code.
#
# The benchmark therefore does not have a single converged answer at $\Delta x = 0.1$ mm: the
# consistent and the lumped codes still differ by 7–12 ms at $P_8$, about 20–30 %.

#
# ```{bibliography}
# ```
