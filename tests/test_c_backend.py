import ctypes
import functools
import threading
from pathlib import Path

from mpi4py import MPI

import numpy as np
import pytest

import beat.c_backend

comm = MPI.COMM_WORLD

# A two-state forward Euler step with a time-dependent term, in the gotranx per-cell signature
TOY_C = r"""
#include <math.h>
void toy(const double *__restrict states, const double t, const double dt,
         const double *__restrict parameters, double *values)
{
    values[0] = states[0] - parameters[0] * states[1] * dt;
    values[1] = states[1] + parameters[1] * states[0] * dt + t * dt;
}
"""


def toy_numpy(states, t, parameters, dt):
    values = np.empty_like(states)
    values[0] = states[0] - parameters[0] * states[1] * dt
    values[1] = states[1] + parameters[1] * states[0] * dt + t * dt
    return values


@pytest.fixture
def cache_dir(tmp_path):
    # All ranks must use rank 0's directory
    return Path(comm.bcast(str(tmp_path), root=0))


@pytest.fixture
def toy(cache_dir):
    return beat.c_backend.compile_scheme(
        TOY_C,
        "toy",
        num_states=2,
        num_parameters=2,
        cache_dir=cache_dir,
    )


def random_states(n_points, seed=1):
    return np.random.default_rng(seed).uniform(-1, 1, size=(2, n_points))


def test_matches_numpy_2d(toy):
    states = random_states(37)
    parameters = np.array([1.5, 0.5])
    result = toy(states=states, t=0.3, parameters=parameters, dt=0.1)
    assert result.shape == states.shape
    assert result is not states
    np.testing.assert_allclose(result, toy_numpy(states, 0.3, parameters, 0.1), rtol=1e-14)


def test_matches_numpy_1d_states(toy):
    states = random_states(1)[:, 0].copy()
    parameters = np.array([1.5, 0.5])
    result = toy(states=states, t=0.3, parameters=parameters, dt=0.1)
    np.testing.assert_allclose(result, toy_numpy(states, 0.3, parameters, 0.1), rtol=1e-14)


def test_spatially_varying_parameters(toy):
    states = random_states(11)
    parameters = np.random.default_rng(2).uniform(0, 2, size=(2, 11))
    result = toy(states=states, t=0.0, parameters=parameters, dt=0.1)
    np.testing.assert_allclose(result, toy_numpy(states, 0.0, parameters, 0.1), rtol=1e-14)


def test_out_argument(toy):
    states = random_states(5)
    parameters = np.array([1.0, 1.0])
    out = np.zeros_like(states)
    result = toy(states=states, t=0.0, parameters=parameters, dt=0.1, out=out)
    assert result is out
    np.testing.assert_allclose(out, toy_numpy(states, 0.0, parameters, 0.1), rtol=1e-14)


def test_out_aliasing_states(toy):
    states = random_states(9)
    expected = toy_numpy(states, 0.2, np.array([1.0, 2.0]), 0.1)
    toy(states=states, t=0.2, parameters=np.array([1.0, 2.0]), dt=0.1, out=states)
    np.testing.assert_allclose(states, expected, rtol=1e-14)


@pytest.mark.parametrize(
    "states, parameters, error",
    [
        (np.zeros((2, 4), dtype=np.float32), np.ones(2), TypeError),
        (np.zeros((4, 2)).T, np.ones(2), ValueError),  # not C-contiguous
        (np.zeros((2, 8))[:, ::2], np.ones(2), ValueError),  # strided
        (np.zeros((2, 4)), np.array([1, 1]), TypeError),  # int parameters
        (np.zeros((2, 4, 1)), np.ones(2), ValueError),  # 3D
        (np.zeros((2, 4)), np.ones((2, 3)), ValueError),  # parameter points mismatch
        ([[0.0], [0.0]], np.ones(2), TypeError),  # not an ndarray
    ],
)
def test_rejects_bad_arrays(toy, states, parameters, error):
    with pytest.raises(error):
        toy(states=states, t=0.0, parameters=parameters, dt=0.1)


def test_rejects_bad_out(toy):
    with pytest.raises(ValueError):
        toy(states=np.zeros((2, 4)), t=0.0, parameters=np.ones(2), dt=0.1, out=np.zeros((2, 5)))


def test_wrong_number_of_states_or_parameters(toy):
    with pytest.raises(ValueError, match="states"):
        toy(states=np.zeros((3, 4)), t=0.0, parameters=np.ones(2), dt=0.1)
    with pytest.raises(ValueError, match="parameters"):
        toy(states=np.zeros((2, 4)), t=0.0, parameters=np.ones(5), dt=0.1)


def test_library_in_cache_dir(toy, cache_dir):
    assert toy.library_path.is_file()
    assert toy.library_path.parent.parent == cache_dir.resolve()
    assert toy.scheme == "toy"


def test_rank0_os_error_raises_on_all_ranks(cache_dir):
    # A regular file where a directory is needed makes mkdir fail on rank 0 (chmod does not
    # work as root). Every rank must raise instead of the others hanging in the broadcast.
    blocker = cache_dir / "blocker"
    if comm.rank == 0:
        blocker.write_text("")
    comm.barrier()
    with pytest.raises(RuntimeError, match="Error"):
        beat.c_backend.compile_scheme(
            TOY_C,
            "toy",
            num_states=2,
            num_parameters=2,
            cache_dir=blocker / "sub",
        )


def count_compiles(monkeypatch):
    calls = []
    original = beat.c_backend._run_compiler

    def counting(cmd):
        if "-shared" in cmd:
            calls.append(cmd)
        return original(cmd)

    monkeypatch.setattr(beat.c_backend, "_run_compiler", counting)
    return calls


def test_cache_hit_does_not_recompile(cache_dir, monkeypatch):
    calls = count_compiles(monkeypatch)
    first = beat.c_backend.compile_scheme(TOY_C, "toy", cache_dir=cache_dir)
    second = beat.c_backend.compile_scheme(TOY_C, "toy", cache_dir=cache_dir)
    assert first.library_path == second.library_path
    if comm.rank == 0:
        assert len(calls) == 1
    else:
        assert len(calls) == 0


def test_flags_change_key(cache_dir):
    a = beat.c_backend.compile_scheme(TOY_C, "toy", cache_dir=cache_dir, cflags=("-O2",))
    b = beat.c_backend.compile_scheme(TOY_C, "toy", cache_dir=cache_dir, cflags=("-O3",))
    assert a.library_path != b.library_path


def test_env_cache_dir(cache_dir, monkeypatch):
    monkeypatch.setenv("BEAT_C_CACHE", str(cache_dir / "env"))
    fun = beat.c_backend.compile_scheme(TOY_C, "toy")
    assert (cache_dir / "env").resolve() in fun.library_path.parents


def test_missing_compiler_raises_on_all_ranks(cache_dir):
    with pytest.raises(RuntimeError, match="does-not-exist-cc"):
        beat.c_backend.compile_scheme(TOY_C, "toy", cache_dir=cache_dir, cc="does-not-exist-cc")


def test_compile_error_raises_with_stderr(cache_dir):
    with pytest.raises(RuntimeError, match="Compiling the C scheme failed"):
        beat.c_backend.compile_scheme("void toy(this is not C", "toy", cache_dir=cache_dir)
    # A failed compile leaves no library behind
    if comm.rank == 0:
        assert not list(cache_dir.rglob(beat.c_backend.LIBRARY_NAME))


def test_unknown_scheme_name_raises(cache_dir):
    with pytest.raises(RuntimeError, match="Compiling the C scheme failed"):
        beat.c_backend.compile_scheme(TOY_C, "not_a_function", cache_dir=cache_dir)


def test_concurrent_compiles_of_same_key(tmp_path):
    source = beat.c_backend.full_source(TOY_C, "toy")
    directory = tmp_path / "key"
    results, errors = [], []

    def work():
        try:
            results.append(beat.c_backend._compile(source, "cc", ("-O2",), directory))
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(set(results)) == 1
    fun = beat.c_backend.CScheme(results[0], "toy")
    states = random_states(3)
    np.testing.assert_allclose(
        fun(states=states, t=0.0, parameters=np.ones(2), dt=0.1),
        toy_numpy(states, 0.0, np.ones(2), 0.1),
        rtol=1e-14,
    )
    # Only the library and the source are left, no temporary files
    assert sorted(p.name for p in directory.iterdir()) == [beat.c_backend.LIBRARY_NAME, "scheme.c"]


def test_check_visible_missing_library_raises_on_all_ranks(tmp_path):
    with pytest.raises(RuntimeError, match="BEAT_C_CACHE"):
        beat.c_backend._check_visible(tmp_path / "missing.so", comm)


ODE_FILE = (
    Path(__file__).parents[1]
    / "odes"
    / "tentusscher_panfilov_2006"
    / "tentusscher_panfilov_2006_epi_cell.ode"
)


@pytest.fixture(scope="module")
def tp06(tmp_path_factory):
    gotranx = pytest.importorskip("gotranx")
    ode = gotranx.load_ode(ODE_FILE)
    code = gotranx.cli.gotran2py.get_code(
        ode,
        scheme=[gotranx.schemes.Scheme.generalized_rush_larsen],
    )
    namespace: dict = {}
    exec(compile(code, "tentusscher_panfilov_2006_epi_cell", "exec"), namespace)
    cache = Path(comm.bcast(str(tmp_path_factory.mktemp("c_cache")), root=0))
    fun = beat.c_backend.from_ode(ode, scheme="generalized_rush_larsen", cache_dir=cache)
    return ode, namespace, fun


def test_from_ode_matches_numpy_grl(tp06):
    ode, model, fun = tp06
    assert fun.num_states == ode.num_states
    assert fun.num_parameters == ode.num_parameters
    parameters = model["init_parameter_values"]()  # stimulus on: covers the upstroke
    states_np = np.zeros((ode.num_states, 20))
    states_np.T[:] = model["init_state_values"]()
    states_c = states_np.copy()
    dt, t = 0.05, 0.0
    for _ in range(100):
        states_np = model["generalized_rush_larsen"](states_np, t, dt, parameters)
        states_c = fun(states=states_c, t=t, parameters=parameters, dt=dt)
        t += dt
    np.testing.assert_allclose(states_c, states_np, rtol=1e-10, atol=1e-12)


def test_c_helpers_match_numpy_model(tp06):
    ode, model, fun = tp06
    assert fun.state_index("V") == model["state_index"]("V")
    assert fun.parameter_index("g_Kr") == model["parameter_index"]("g_Kr")
    np.testing.assert_allclose(fun.init_state_values(), model["init_state_values"]())
    np.testing.assert_allclose(fun.init_parameter_values(), model["init_parameter_values"]())
    with pytest.raises(KeyError):
        fun.state_index("not_a_state")
    with pytest.raises(KeyError):
        fun.parameter_index("not_a_parameter")


def test_init_values_need_counts(toy):
    unknown = beat.c_backend.CScheme(toy.library_path, "toy")
    with pytest.raises(ValueError, match="num_states"):
        unknown.init_state_values()


def test_from_ode_unknown_scheme_raises_on_all_ranks(tp06, cache_dir):
    ode, _, _ = tp06
    with pytest.raises(RuntimeError):
        beat.c_backend.from_ode(ode, scheme="not_a_scheme", cache_dir=cache_dir)


def test_target_signature_only_for_native_flags():
    # Non-native flags should return empty string
    result = beat.c_backend.target_signature("cc", ("-O3",))
    assert result == ""

    # Native flags should return a non-empty string containing architecture macros
    result = beat.c_backend.target_signature("cc", ("-O3", "-march=native"))
    assert result != ""
    assert "__x86_64__" in result or "__aarch64__" in result


def test_target_signature_changes_key(cache_dir, monkeypatch):
    # Compile with fake signature A
    monkeypatch.setattr(
        beat.c_backend,
        "target_signature",
        lambda cc, flags: "cpu-A",
    )
    lib_a = beat.c_backend.compile_scheme(
        TOY_C,
        "toy",
        num_states=2,
        num_parameters=2,
        cache_dir=cache_dir,
        cflags=("-O2", "-march=native"),
    )

    # Compile with fake signature B
    monkeypatch.setattr(
        beat.c_backend,
        "target_signature",
        lambda cc, flags: "cpu-B",
    )
    lib_b = beat.c_backend.compile_scheme(
        TOY_C,
        "toy",
        num_states=2,
        num_parameters=2,
        cache_dir=cache_dir,
        cflags=("-O2", "-march=native"),
    )

    # The two libraries should be in different cache directories due to different keys
    assert lib_a.library_path != lib_b.library_path


@functools.cache
def _unit_square(n):
    """The unit square with ``n`` x ``n`` triangles, built once for the whole module.

    Tests compare (or copy) ``x.array`` between objects built on it, entry by entry. That holds
    only on one mesh: in parallel two builds of a mesh can be partitioned and numbered
    differently (dolfinx 0.12 with OpenMPI does so between calls).
    """
    import dolfinx

    return dolfinx.mesh.create_unit_square(comm, n, n, dolfinx.mesh.CellType.triangle)


@pytest.fixture(autouse=True, scope="module")
def _free_shared_meshes():
    yield
    _unit_square.cache_clear()


def run_monodomain(fun, model, num_states):
    import dolfinx
    import ufl

    import beat

    mesh = _unit_square(10)  # the runs a test compares share it (see _unit_square)
    time = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
    tdim = mesh.topology.dim
    cells = dolfinx.mesh.locate_entities(
        mesh,
        tdim,
        lambda x: np.logical_and(x[0] <= 0.2 + 1e-10, x[1] <= 0.2 + 1e-10),
    )
    tags = dolfinx.mesh.meshtags(mesh, tdim, cells, np.full(len(cells), 1, dtype=np.int32))
    dx = ufl.dx(domain=mesh, subdomain_data=tags)
    stim = ufl.conditional(ufl.le(time, 2.0), dolfinx.fem.Constant(mesh, 100.0), 0.0)
    pde = beat.MonodomainModel(
        time=time,
        mesh=mesh,
        M=0.1,
        I_s=beat.Stimulus(expr=stim, dZ=dx, marker=1),
    )
    ode = beat.odesolver.DolfinODESolver(
        v_ode=dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("P", 1))),
        v_pde=pde.state,
        fun=fun,
        init_states=model["init_state_values"](),
        parameters=model["init_parameter_values"](stim_amplitude=0.0),
        num_states=num_states,
        v_index=model["state_index"]("V"),
    )
    solver = beat.SplittingSolver(pde=pde, ode=ode)
    t, dt = 0.0, 0.05
    for _ in range(60):
        solver.step((t, t + dt))
        t += dt
    return pde.state.x.array.copy()


def test_monodomain_c_matches_numpy(tp06):
    ode, model, fun = tp06
    v_numpy = run_monodomain(model["generalized_rush_larsen"], model, ode.num_states)
    v_c = run_monodomain(fun, model, ode.num_states)
    # Reduce before asserting so that every rank reaches both collectives
    v_peak = comm.allreduce(v_numpy.max(initial=-np.inf), op=MPI.MAX)
    difference = comm.allreduce(np.max(np.abs(v_c - v_numpy), initial=0.0), op=MPI.MAX)
    assert v_peak > 0.0  # the stimulus produced an action potential
    assert difference <= 1e-9


requires_openmp = pytest.mark.skipif(
    not beat.c_backend.openmp_available(),
    reason="the C compiler does not support -fopenmp",
)


@requires_openmp
def test_openmp_identical_to_serial(tp06):
    ode, model, serial = tp06
    threaded = beat.c_backend.from_ode(
        ode,
        scheme="generalized_rush_larsen",
        cache_dir=serial.library_path.parent.parent,
        openmp=True,
        num_threads=2,
    )
    assert threaded.library_path != serial.library_path
    assert threaded.openmp
    assert threaded.max_threads() == 2
    parameters = model["init_parameter_values"]()
    states = np.zeros((ode.num_states, 5000))
    states.T[:] = model["init_state_values"]()
    a, b = states.copy(), states.copy()
    t, dt = 0.0, 0.05
    for _ in range(40):
        a = serial(states=a, t=t, parameters=parameters, dt=dt)
        b = threaded(states=b, t=t, parameters=parameters, dt=dt)
        t += dt
    np.testing.assert_array_equal(a, b)


def test_serial_max_threads_is_one(toy):
    assert toy.max_threads() == 1


def test_openmp_with_unsupported_flag_raises(cache_dir):
    # A compiler that rejects every flag stands in for one without OpenMP support
    with pytest.raises(RuntimeError, match="OpenMP"):
        beat.c_backend.compile_scheme(
            TOY_C,
            "toy",
            cache_dir=cache_dir,
            openmp=True,
            cflags=("-not-a-real-flag",),
        )


def test_num_threads_without_openmp_raises():
    with pytest.raises(ValueError, match="openmp=True"):
        beat.c_backend.compile_scheme(TOY_C, "toy", num_threads=2)


def test_num_threads_below_one_raises():
    with pytest.raises(ValueError, match="at least 1"):
        beat.c_backend.compile_scheme(TOY_C, "toy", openmp=True, num_threads=0)


def test_cflags_string_raises():
    with pytest.raises(TypeError, match="cflags"):
        beat.c_backend.compile_scheme(TOY_C, "toy", cflags="-O3")


def test_read_only_out_raises(toy):
    states = np.ones((2, 3))
    out = np.empty_like(states)
    out.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        toy(states, 0.0, np.array([1.0, 2.0]), 0.1, out=out)
    # A read-only states is only read
    states.flags.writeable = False
    result = toy(states, 0.0, np.array([1.0, 2.0]), 0.1)
    assert result.shape == (2, 3)


def _big_c(n):
    return f"""
void big(const double *__restrict states, const double t, const double dt,
         const double *__restrict parameters, double *values)
{{
    for (int i = 0; i < {n}; i++) {{
        values[i] = states[i] + dt * parameters[i] * (i + 1) + t;
    }}
}}
"""


def _check_big(fun, n, n_points):
    rng = np.random.default_rng(0)
    states = np.ascontiguousarray(rng.random((n, n_points)))
    factor = np.arange(1, n + 1)[:, None]
    p1 = rng.random(n)
    p2 = np.ascontiguousarray(rng.random((n, n_points)))
    t, dt = 0.3, 0.01
    r1 = fun(states, t, p1, dt)
    np.testing.assert_allclose(r1, states + dt * p1[:, None] * factor + t)
    r2 = fun(states, t, p2, dt)
    np.testing.assert_allclose(r2, states + dt * p2 * factor + t)
    return r1, r2


def test_many_states_and_parameters_heap_path(cache_dir):
    n = 300
    kwargs = dict(num_states=n, num_parameters=n, cache_dir=cache_dir)
    serial = beat.c_backend.compile_scheme(_big_c(n), "big", **kwargs)
    s1, s2 = _check_big(serial, n, 7)
    if beat.c_backend.openmp_available():
        threaded = beat.c_backend.compile_scheme(
            _big_c(n),
            "big",
            openmp=True,
            num_threads=2,
            **kwargs,
        )
        t1, t2 = _check_big(threaded, n, 7)
        np.testing.assert_array_equal(s1, t1)
        np.testing.assert_array_equal(s2, t2)


def test_many_states_and_parameters_exceed_the_stack_buffer(cache_dir):
    # 3 * 400 doubles do not fit in the 4 * BEAT_STACK_SIZE of the stack buffer
    n = 400
    kwargs = dict(num_states=n, num_parameters=n, cache_dir=cache_dir)
    serial = beat.c_backend.compile_scheme(_big_c(n), "big", **kwargs)
    s1, s2 = _check_big(serial, n, 7)
    if beat.c_backend.openmp_available():
        threaded = beat.c_backend.compile_scheme(
            _big_c(n),
            "big",
            openmp=True,
            num_threads=2,
            **kwargs,
        )
        t1, t2 = _check_big(threaded, n, 7)
        np.testing.assert_array_equal(s1, t1)
        np.testing.assert_array_equal(s2, t2)


def test_build_library_custom_names_and_description(tmp_path):
    source = "int beat_test_answer(void) { return 42; }\n"
    library = beat.c_backend.build_library(
        source,
        cc=beat.c_backend.default_compiler(),
        cflags=("-O2",),
        cache_dir=tmp_path,
        comm=MPI.COMM_SELF,
        library_name="libbeat_test.so",
        source_name="test.c",
        description="test library",
    )
    assert library.name == "libbeat_test.so"
    assert (library.parent / "test.c").read_text() == source
    lib = ctypes.CDLL(str(library))
    assert lib.beat_test_answer() == 42


def test_build_library_error_uses_description(tmp_path):
    with pytest.raises(RuntimeError, match="Compiling the test library failed"):
        beat.c_backend.build_library(
            "this is not C",
            cc=beat.c_backend.default_compiler(),
            cflags=("-O2",),
            cache_dir=tmp_path,
            comm=MPI.COMM_SELF,
            library_name="libbeat_test.so",
            source_name="test.c",
            description="test library",
        )


def test_default_scheme_is_rush_larsen_2():
    import inspect

    for f in (
        beat.c_backend.compile_scheme,
        beat.c_backend.generate_c_code,
        beat.c_backend.from_ode,
    ):
        assert inspect.signature(f).parameters["scheme"].default == "rush_larsen_2"


# The same step with two missing variables, which the other half of a split model would supply
TOY_MISSING_C = r"""
void toy_m(const double *__restrict states, const double t, const double dt,
           const double *__restrict parameters, double *values,
           const double *__restrict missing_variables)
{
    values[0] = states[0] + dt * (missing_variables[0] - parameters[0] * states[0]);
    values[1] = states[1] + dt * missing_variables[1] * t;
}
"""


def toy_missing_numpy(states, t, parameters, dt, missing):
    values = np.empty_like(states)
    values[0] = states[0] + dt * (missing[0] - parameters[0] * states[0])
    values[1] = states[1] + dt * missing[1] * t
    return values


@pytest.fixture
def toy_missing(cache_dir):
    return beat.c_backend.compile_scheme(
        TOY_MISSING_C,
        "toy_m",
        num_states=2,
        num_parameters=1,
        num_missing_variables=2,
        cache_dir=cache_dir,
    )


def test_missing_per_point_matches_numpy(toy_missing):
    states = random_states(37)
    missing = random_states(37, seed=5)
    parameters = np.array([1.5])
    result = toy_missing(
        states=states,
        t=0.3,
        parameters=parameters,
        dt=0.1,
        missing_variables=missing,
    )
    expected = toy_missing_numpy(states, 0.3, parameters, 0.1, missing)
    np.testing.assert_allclose(result, expected, rtol=1e-14)


def test_missing_shared_vector_matches_numpy(toy_missing):
    states = random_states(37)
    parameters = np.array([1.5])
    shared = np.array([0.3, -0.2])
    result = toy_missing(
        states=states,
        t=0.3,
        parameters=parameters,
        dt=0.1,
        missing_variables=shared,
    )
    expected = toy_missing_numpy(states, 0.3, parameters, 0.1, shared[:, None])
    np.testing.assert_allclose(result, expected, rtol=1e-14)


def test_missing_required(toy_missing):
    with pytest.raises(ValueError, match="2 missing variables"):
        toy_missing(states=random_states(4), t=0.0, parameters=np.array([1.5]), dt=0.1)


def test_missing_refused_without_them(toy):
    with pytest.raises(ValueError, match="missing"):
        toy(
            states=random_states(4),
            t=0.0,
            parameters=np.array([1.0, 1.0]),
            dt=0.1,
            missing_variables=np.zeros(2),
        )


@pytest.mark.parametrize(
    "missing, error",
    [
        (np.zeros((3, 37)), "missing"),
        (np.zeros((2, 36)), "missing"),
        (np.zeros((2, 37, 1)), "1D or 2D"),
        (np.asfortranarray(np.zeros((2, 37))), "C-contiguous"),
        (np.zeros(3), "missing"),
    ],
)
def test_missing_wrong_shape(toy_missing, missing, error):
    with pytest.raises(ValueError, match=error):
        toy_missing(
            states=random_states(37),
            t=0.0,
            parameters=np.array([1.5]),
            dt=0.1,
            missing_variables=missing,
        )


def test_missing_and_out_aliasing(toy_missing):
    states = random_states(9)
    missing = random_states(9, seed=7)
    parameters = np.array([1.5])
    expected = toy_missing_numpy(states, 0.2, parameters, 0.1, missing)
    toy_missing(
        states=states,
        t=0.2,
        parameters=parameters,
        dt=0.1,
        out=states,
        missing_variables=missing,
    )
    np.testing.assert_allclose(states, expected, rtol=1e-14)


def test_missing_define_is_part_of_the_source():
    plain = beat.c_backend.full_source(TOY_MISSING_C, "toy_m")
    with_missing = beat.c_backend.full_source(TOY_MISSING_C, "toy_m", missing=True)
    assert "#define BEAT_MISSING" in with_missing
    assert "#define BEAT_MISSING" not in plain
    assert plain != with_missing


def test_missing_count_the_function_does_not_take_is_a_compile_error(cache_dir):
    with pytest.raises(RuntimeError, match="too many arguments"):
        beat.c_backend.compile_scheme(
            TOY_C,
            "toy",
            num_states=2,
            num_parameters=2,
            num_missing_variables=1,
            cache_dir=cache_dir,
        )


def test_negative_missing_count_raises(cache_dir):
    with pytest.raises(ValueError, match="num_missing_variables"):
        beat.c_backend.compile_scheme(
            TOY_MISSING_C,
            "toy_m",
            num_missing_variables=-1,
            cache_dir=cache_dir,
        )


def test_missing_index_needs_missing_variables(toy):
    with pytest.raises(ValueError, match="no missing variables"):
        toy.missing_index("x")


# The missing variables alone (2 + 1 + 1100 doubles) do not fit in the 4 * BEAT_STACK_SIZE doubles
# of the stack buffer, so they are what takes the heap path
_MANY_MISSING = 1100
MANY_MISSING_C = f"""
void many(const double *__restrict states, const double t, const double dt,
          const double *__restrict parameters, double *values,
          const double *__restrict missing_variables)
{{
    double total = 0.0;
    for (int i = 0; i < {_MANY_MISSING}; i++) {{
        total += missing_variables[i];
    }}
    values[0] = states[0] + dt * total;
    values[1] = states[1] + parameters[0] * missing_variables[{_MANY_MISSING - 1}];
}}
"""


def _check_many_missing(fun):
    rng = np.random.default_rng(0)
    n_points = 7
    states = np.ascontiguousarray(rng.random((2, n_points)))
    parameters = np.array([0.7])
    dt = 0.01
    per_point = np.ascontiguousarray(rng.random((_MANY_MISSING, n_points)))
    shared = rng.random(_MANY_MISSING)
    results = []
    for missing in (per_point, shared):
        columns = missing if missing.ndim == 2 else missing[:, None]
        result = fun(states, 0.0, parameters, dt, missing_variables=missing)
        expected = np.empty_like(states)
        expected[0] = states[0] + dt * columns.sum(axis=0)
        expected[1] = states[1] + parameters[0] * columns[-1]
        np.testing.assert_allclose(result, expected, rtol=1e-13)
        results.append(result)
    return results


def test_many_missing_variables_heap_path(cache_dir):
    kwargs = dict(
        num_states=2,
        num_parameters=1,
        num_missing_variables=_MANY_MISSING,
        cache_dir=cache_dir,
    )
    serial = beat.c_backend.compile_scheme(MANY_MISSING_C, "many", **kwargs)
    s1, s2 = _check_many_missing(serial)
    if beat.c_backend.openmp_available():
        threaded = beat.c_backend.compile_scheme(
            MANY_MISSING_C,
            "many",
            openmp=True,
            num_threads=2,
            **kwargs,
        )
        t1, t2 = _check_many_missing(threaded)
        np.testing.assert_array_equal(s1, t1)
        np.testing.assert_array_equal(s2, t2)


@requires_openmp
def test_openmp_missing_identical_to_serial(toy_missing, cache_dir):
    threaded = beat.c_backend.compile_scheme(
        TOY_MISSING_C,
        "toy_m",
        num_states=2,
        num_parameters=1,
        num_missing_variables=2,
        openmp=True,
        num_threads=2,
        cache_dir=cache_dir,
    )
    states = random_states(1000)
    missing = random_states(1000, seed=3)
    parameters = np.array([1.5])
    a = toy_missing(states, 0.3, parameters, 0.1, missing_variables=missing)
    b = threaded(states, 0.3, parameters, 0.1, missing_variables=missing)
    np.testing.assert_array_equal(a, b)


# Probes that write the size of the OpenMP team, to pin that the parallel region is the point loop
TEAM_C = r"""
#include <omp.h>
void team(const double *__restrict states, const double t, const double dt,
          const double *__restrict parameters, double *values)
{
    values[0] = omp_get_num_threads();
}
"""

TEAM_MISSING_C = r"""
#include <omp.h>
void team_m(const double *__restrict states, const double t, const double dt,
            const double *__restrict parameters, double *values,
            const double *__restrict missing_variables)
{
    values[0] = omp_get_num_threads();
}
"""


@requires_openmp
@pytest.mark.parametrize("missing", [False, True])
def test_openmp_point_loop_runs_in_a_team(cache_dir, missing):
    scheme = beat.c_backend.compile_scheme(
        TEAM_MISSING_C if missing else TEAM_C,
        "team_m" if missing else "team",
        num_states=1,
        num_parameters=1,
        num_missing_variables=1 if missing else 0,
        openmp=True,
        num_threads=2,
        cache_dir=cache_dir,
    )
    kwargs = {"missing_variables": np.zeros(1)} if missing else {}
    result = scheme(np.zeros((1, 1000)), 0.0, np.zeros(1), 0.1, **kwargs)
    np.testing.assert_array_equal(result, 2.0)


# A FitzHugh-Nagumo-like cell whose current reads the state ``z`` of a mechanics component
SPLIT_ODE = """
states("cell", v=-1.0, w=0.0)
states("mechanics", zb=0.0, za=0.0)
parameters("cell", a=0.7, b=0.8, tau=12.5, k=0.5, k2=0.4, I_stim=0.3)
parameters("mechanics", kz=0.05, tz=5.0)
expressions("cell")
dv_dt = v - v**3 / 3 - w + I_stim + k * zb
dw_dt = (v + a - b * w) / tau + k2 * za
expressions("mechanics")
dzb_dt = kz * v - zb / tz
dza_dt = kz * w - za / tz
"""


@pytest.fixture(scope="module")
def split_model(tmp_path_factory):
    gotranx = pytest.importorskip("gotranx")
    path = Path(tmp_path_factory.mktemp("split_ode")) / "split.ode"
    path.write_text(SPLIT_ODE)
    ode = gotranx.load_ode(path)
    mechanics = ode.get_component("mechanics")
    ep = ode - mechanics
    code = gotranx.cli.gotran2py.get_code(ep, scheme=[gotranx.schemes.Scheme.rush_larsen_2])
    namespace: dict = {}
    exec(compile(code, "split_ep", "exec"), namespace)
    cache = Path(comm.bcast(str(tmp_path_factory.mktemp("c_cache_split")), root=0))
    fun = beat.c_backend.from_ode(ep, cache_dir=cache)
    return ep, namespace, fun


def test_from_ode_split_matches_numpy(split_model):
    ep, model, fun = split_model
    assert fun.num_missing_variables == len(ep.missing_variables) == 2
    # Several variables, so that an order of the C arguments that differs from gotranx's fails
    for name in ("za", "zb"):
        assert fun.missing_index(name) == model["missing"][name]
    with pytest.raises(KeyError):
        fun.missing_index("nope")
    n_points = 20
    parameters = model["init_parameter_values"]()
    states_np = np.zeros((ep.num_states, n_points))
    states_np.T[:] = model["init_state_values"]()
    states_c = states_np.copy()
    missing = np.random.default_rng(3).uniform(-1, 1, size=(2, n_points))
    assert not np.allclose(missing[0], missing[1])
    dt, t = 0.05, 0.0
    for _ in range(200):
        states_np = model["rush_larsen_2"](
            states_np,
            t,
            dt,
            parameters,
            missing_variables=missing,
        )
        states_c = fun(
            states=states_c,
            t=t,
            parameters=parameters,
            dt=dt,
            missing_variables=missing,
        )
        t += dt
    np.testing.assert_allclose(states_c, states_np, rtol=1e-12, atol=1e-14)


def _split_ode_solver(split_model, fun):
    import dolfinx

    import beat

    ep, model, _ = split_model
    mesh = _unit_square(8)  # the solvers a test compares share it (see _unit_square)
    V = dolfinx.fem.functionspace(mesh, ("P", 1))
    values = {"za": lambda x: np.sin(3 * x[0]) + x[1], "zb": lambda x: np.cos(2 * x[1]) - x[0]}
    missing = np.zeros((2, V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts))
    for name, expression in values.items():
        z = dolfinx.fem.Function(V)
        z.interpolate(expression)
        missing[model["missing"][name], :] = z.x.array
    return beat.odesolver.DolfinODESolver(
        v_ode=dolfinx.fem.Function(V),
        v_pde=dolfinx.fem.Function(V),
        fun=fun,
        init_states=model["init_state_values"](),
        parameters=model["init_parameter_values"](),
        num_states=ep.num_states,
        v_index=model["state_index"]("v"),
        missing_variables=missing,
        num_missing_variables=2,
    )


def test_dolfin_ode_solver_with_c_missing_variables(split_model):
    ep, model, fun = split_model
    numpy_solver = _split_ode_solver(split_model, model["rush_larsen_2"])
    c_solver = _split_ode_solver(split_model, fun)
    t, dt = 0.0, 0.05
    for _ in range(50):
        numpy_solver.step(t, dt)
        c_solver.step(t, dt)
        t += dt
    # Reduce before asserting so that every rank reaches the collective
    v = numpy_solver.values[0]
    spread = comm.allreduce(v.max(initial=-np.inf), op=MPI.MAX) - comm.allreduce(
        v.min(initial=np.inf),
        op=MPI.MIN,
    )
    difference = comm.allreduce(
        np.max(np.abs(c_solver.values - numpy_solver.values), initial=0.0),
        op=MPI.MAX,
    )
    assert spread > 0.0  # the missing values drive the cells apart
    assert difference <= 1e-12 * max(1.0, np.abs(numpy_solver.values).max())


def test_from_ode_without_missing_unchanged(tp06):
    ode, model, fun = tp06
    assert fun.num_missing_variables == 0
    with pytest.raises(ValueError, match="missing"):
        fun.missing_index("anything")


def test_library_with_missing_variables_needs_the_count(toy_missing):
    # Without the count, the call would pass NULL for the missing variables
    with pytest.raises(ValueError, match="missing variables"):
        beat.c_backend.CScheme(toy_missing.library_path, "toy_m")


def test_library_without_missing_variables_refuses_a_count(toy):
    # With a count, the driver would ignore the array that is passed
    with pytest.raises(ValueError, match="missing variables"):
        beat.c_backend.CScheme(toy.library_path, "toy", num_missing_variables=2)


def test_library_loaded_by_path_with_its_count(toy, toy_missing):
    beat.c_backend.CScheme(toy.library_path, "toy")
    loaded = beat.c_backend.CScheme(toy_missing.library_path, "toy_m", num_missing_variables=2)
    states = random_states(4)
    missing = np.array([0.3, 0.4])
    np.testing.assert_array_equal(
        loaded(states, 0.3, np.array([1.5]), 0.1, missing_variables=missing),
        toy_missing(states, 0.3, np.array([1.5]), 0.1, missing_variables=missing),
    )


def test_library_from_an_older_beat_is_refused(tmp_path):
    # The ABI of beat before the missing variables had no beat_takes_missing_variables
    library = beat.c_backend.build_library(
        "void beat_scheme_vec(void) {}\n",
        cc=beat.c_backend.default_compiler(),
        cflags=("-O2",),
        cache_dir=tmp_path,
        comm=MPI.COMM_SELF,
        library_name="libbeat_old.so",
        source_name="old.c",
        description="old library",
    )
    with pytest.raises(ValueError, match="older"):
        beat.c_backend.CScheme(library, "old")
