# # Niederer benchmark
# In this example we will use the same setup as in the Niederer benchmark {cite}`niederer2011verification`.
# It is a standard convergence/cross-code benchmark for monodomain solvers: a small cuboid slab of
# tissue with a detailed ionic current model (the ten Tusscher–Panfilov 2006 epicardial model), a
# conductivity tensor $M$ built from the "Niederer" literature conductivity values, and a stimulus
# $I_{stim}$ applied in one corner. The quantity of interest is the local activation time — the first
# time $v$ crosses $0$ mV — at nine fixed points in the slab, for a range of spatial and temporal
# resolutions $dx$, $dt$. See the [mathematical background](../docs/math_background.md) page for the
# underlying monodomain model and notation used below.

from pathlib import Path
import json
import time
import logging

from mpi4py import MPI

import os
import dolfinx
import scifem
import numpy as np
import numpy.typing as npt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if os.environ.get("NO_PYVISTA", "0") == "1":
    pyvista = None
    logger.warning("Turn off pyvista")
else:
    try:
        import pyvista  # type: ignore[no-redef, assignment]
    except ImportError:
        pyvista = None  # type: ignore[no-redef]
        logger.warning("pyvista not installed, skipping visualization")


import gotranx
import matplotlib.pyplot as plt

import beat


def setup_initial_conditions() -> npt.NDArray:
    ic = {
        "V": -85.23,  # mV
        "Xr1": 0.00621,
        "Xr2": 0.4712,
        "Xs": 0.0095,
        "m": 0.00172,
        "h": 0.7444,
        "j": 0.7045,
        "d": 3.373e-05,
        "f": 0.7888,
        "f2": 0.9755,
        "fCass": 0.9953,
        "s": 0.999998,
        "r": 2.42e-08,
        "Ca_i": 0.000126,  # millimolar
        "R_prime": 0.9073,
        "Ca_SR": 3.64,  # millimolar
        "Ca_ss": 0.00036,  # millimolar
        "Na_i": 8.604,  # millimolar
        "K_i": 136.89,  # millimolar
    }
    values = model.init_state_values(**ic)
    return values


comm = MPI.COMM_WORLD
# +
dx = 0.5
dt = 0.05
# Increase T to 100 to reproduce Niederer benchmark
T = 20.0

here = Path.cwd()

model_path = Path("tentusscher_panfilov_2006_epi_cell.py")
if not model_path.is_file() or "def rush_larsen_2" not in model_path.read_text():
    here = Path.cwd()
    cell_ode = gotranx.load_ode(
        here
        / ".."
        / "odes"
        / "tentusscher_panfilov_2006"
        / "tentusscher_panfilov_2006_epi_cell.ode",
    )
    code = gotranx.cli.gotran2py.get_code(
        cell_ode,
        scheme=[gotranx.schemes.Scheme.rush_larsen_2],
    )
    model_path.write_text(code)

import tentusscher_panfilov_2006_epi_cell as model

fun = model.rush_larsen_2
init_states = setup_initial_conditions()
parameters = model.init_parameter_values(stim_amplitude=0.0)

mesh_unit = "mm"

Lx = 20.0 * beat.units.ureg("mm").to(mesh_unit).magnitude
Ly = 7 * beat.units.ureg("mm").to(mesh_unit).magnitude
Lz = 3 * beat.units.ureg("mm").to(mesh_unit).magnitude
dx_mm = dx * beat.units.ureg("mm").to(mesh_unit).magnitude

geo = beat.geometry.get_3D_slab_geometry(
    comm=comm,
    Lx=Lx,
    Ly=Ly,
    Lz=Lz,
    dx=dx_mm,
)
ode_space = dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1))

if pyvista is not None:
    plotter = pyvista.Plotter()
    grid = pyvista.UnstructuredGrid(*dolfinx.plot.vtk_mesh(geo.mesh))
    plotter.add_mesh(grid, show_edges=True)
    plotter.show_grid()
    plotter.add_axes(line_width=5)
    plotter.show_axes()
    plotter.view_xy()

    if not pyvista.OFF_SCREEN:
        plotter.show()
    else:
        figure = plotter.screenshot("niederer_mesh.png")

# +
# Literature values for the intracellular/extracellular conductivities and the surface to volume
# ratio $\chi$, used below to build the conductivity tensor $M$.
conductivities = beat.conductivities.default_conductivities("Niederer")
# Membrane capacitance $C_m$
C_m = beat.units.ureg.Quantity(1.0, "uF/cm**2")

time_constant = dolfinx.fem.Constant(geo.mesh, 0.0)
L = 1.5 * beat.units.ureg("mm").to(mesh_unit).magnitude
S1_marker = 1
L = 1.5


tol = 1.0e-10


def S1_subdomain(x):
    return np.logical_and(
        np.logical_and(x[0] <= L + tol, x[1] <= L + tol),
        x[2] <= L + tol,
    )


cells = dolfinx.mesh.locate_entities(geo.mesh, geo.mesh.topology.dim, S1_subdomain)
S1_markers = dolfinx.mesh.meshtags(
    geo.mesh,
    geo.mesh.topology.dim,
    cells,
    np.full(len(cells), S1_marker, dtype=np.int32),
)

# The stimulus current $I_{stim}$, applied to the S1 corner subdomain defined above.

I_s = beat.stimulation.define_stimulus(
    mesh=geo.mesh,
    chi=conductivities["chi"],
    time=time_constant,
    subdomain_data=S1_markers,
    marker=S1_marker,
    mesh_unit=mesh_unit,
    amplitude=50_000.0,
)

# The conductivity tensor $M$, built from the fibre direction `geo.f0` and the conductivities above.

assert geo.f0 is not None
M = beat.conductivities.define_conductivity_tensor(
    f0=geo.f0,
    **conductivities,
)

# The PDE uses the consistent mass matrix, beat's default. openCARP and CARPentry lump the mass
# matrix by default (openCARP's `mass_lumping = 1`); add `"lump_mass": True` to `params` below to
# do the same and compare like for like. Lumping delays activation on coarse meshes {cite}`niederer2011verification` (Section 6): with openCARP 19 on
# this slab at $dx = 0.5$ mm, $dt = 0.05$ ms, P8 activates at 67 ms with lumping and 38 ms without.
# See the [mathematical background](../docs/math_background.md) page.

params = {
    "petsc_options": {
        "ksp_type": "cg",
        "pc_type": "hypre",
        "pc_hypre_type": "boomeramg",
    },
}

save_freq = int(1.0 / dt)
# Create a monitor to log the solver time and performance metrics every `save_freq` time steps
monitor = beat.PerformanceMonitor(log_frequency=save_freq)


pde = beat.MonodomainModel(
    time=time_constant,
    mesh=geo.mesh,
    M=M,
    I_s=I_s,
    params=params,
    C_m=C_m.to(f"uF/{mesh_unit}**2").magnitude,
    dx=I_s.dZ,
    monitor=monitor,
)
ode = beat.odesolver.DolfinODESolver(
    v_ode=dolfinx.fem.Function(ode_space),
    v_pde=pde.state,
    fun=fun,
    init_states=init_states,
    parameters=parameters,
    num_states=len(init_states),
    v_index=model.state_index("V"),
    monitor=monitor,
)

# Combine the PDE and ODE solver. We use Strang splitting (the default) without merged half-steps: we read `v` after every step
# (activation times), which merged half-steps would delay by up to half a time step.

# +
solver = beat.SplittingSolver(pde=pde, ode=ode, monitor=monitor)
output_dir = Path("results-niederer-benchmark")
output_dir.mkdir(exist_ok=True)
filename = output_dir / f"results-{dt}-{dx}.xdmf"
filename.unlink(missing_ok=True)
filename.with_suffix(".h5").unlink(missing_ok=True)

vtx = dolfinx.io.VTXWriter(
    comm,
    "niederer_benchmark.bp",
    [solver.v],
    engine="BP4",
)

points = {
    "P1": (0, 0, 0),
    "P2": (0.0, Ly, 0.0),
    "P3": (Lx, 0.0, 0.0),
    "P4": (Lx, Ly, 0.0),
    "P5": (0.0, 0.0, Lz),
    "P6": (0.0, Ly, Lz),
    "P7": (Lx, 0.0, Lz),
    "P8": (Lx, Ly, Lz),
    "P9": (Lx / 2, Ly / 2, Lz / 2),
}

# +
activation_times = {p: -1.0 for p in points}
save_freq = int(1.0 / dt)

i = 0
if pyvista is not None:
    plotter_voltage = pyvista.Plotter()
    viridis = plt.get_cmap("viridis")
    grid.point_data["V"] = solver.v.x.array
    grid.set_active_scalars("V")
    renderer = plotter_voltage.add_mesh(
        grid,
        show_edges=True,
        lighting=False,
        cmap=viridis,
        clim=[-90.0, 40.0],
    )
    gif_file = Path("niederer_benchmark.gif")
    gif_file.unlink(missing_ok=True)
    plotter_voltage.open_gif(gif_file.as_posix())

T = 20
# T = 100  # Change to 100 to reproduce Niederer benchmark
t = 0.0
times: list[float] = []
while t < T + 1e-12 and any(at < 0.0 for at in activation_times.values()):
    v = solver.v.x.array
    if i % save_freq == 0:
        logger.info(f"Solve for {t=:.2f}, {v.max() =}, {v.min() =}")
        if len(times) > 0:
            logger.info(f"Average solver time per time step: {np.mean(times):.5f} s")
        logger.info(activation_times)
        vtx.write(t)
        if pyvista is not None:
            grid.point_data["V"] = solver.v.x.array
            plotter_voltage.write_frame()
    t0 = time.perf_counter()
    solver.step((t, t + dt))
    times.append(time.perf_counter() - t0)
    for p in points:
        value = scifem.evaluate_function(solver.v, [points[p]]).squeeze()
        if value > 0.0 and activation_times[p] < 0.0:
            activation_times[p] = t
    i += 1
    t += dt

if pyvista is not None:
    plotter_voltage.close()

monitor.display_summary()
monitor.save_summary(output_dir / "performance_summary.json")
# -

# ![_](niederer_benchmark.gif)

# Save activation times
activation_times["dx"] = dx
activation_times["dt"] = dt
at_file_name = output_dir / "activation_times.json"
if at_file_name.is_file():
    all_at = json.loads(at_file_name.read_text())
else:
    all_at = []
all_at.append(activation_times)
at_file_name.write_text(json.dumps(all_at, indent=2))

# The activation times are saved in the file `output-niederer-benchmark/activation_times.json`.
# The file contains a list of dictionaries, each dictionary contains the activation times for a specific dx and dt.
# Here are the activation times for the different dx and dt:
#
# |    |   dx |    dt |    P1 |     P2 |     P3 |     P4 |     P5 |     P6 |     P7 |     P8 |     P9 |
# |---:|-----:|------:|------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
# |  0 |  0.5 | 0.05  | 1.25  | 51.1   | 34.9   | 58.9   | 14.1   | 49.5   | 34     | 56.65  | 26.05  |
# |  1 |  0.5 | 0.01  | 1.22  | 50.85  | 33.96  | 58.05  | 13.98  | 49.36  | 33.07  | 55.91  | 25.64  |
# |  2 |  0.5 | 0.005 | 1.215 | 50.775 | 33.825 | 57.96  | 13.97  | 49.345 | 32.945 | 55.825 | 25.595 |
# |  3 |  0.2 | 0.05  | 1.25  | 29.7   | 32.9   | 40.2   |  9.55  | 30     | 32.95  | 39.9   | 18.9   |
# |  4 |  0.2 | 0.01  | 1.24  | 29.09  | 31.25  | 38.66  |  9.34  | 29.4   | 31.29  | 38.42  | 18.14  |
# |  5 |  0.2 | 0.005 | 1.235 | 29.015 | 31.05  | 38.475 |  9.315 | 29.32  | 31.08  | 38.235 | 18.045 |
# |  6 |  0.1 | 0.05  | 1.25  | 26.85  | 33.3   | 40.35  |  8.4   | 27.5   | 33.85  | 40.55  | 18.95  |
# |  7 |  0.1 | 0.01  | 1.23  | 25.64  | 31.46  | 38.08  |  8.03  | 26.24  | 31.94  | 38.21  | 17.95  |
# |  8 |  0.1 | 0.005 | 1.225 | 25.5   | 31.26  | 37.81  |  7.99  | 26.09  | 31.72  | 37.93  | 17.835 |


#
# ```{bibliography}
# ```
