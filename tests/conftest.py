import gc
import sys
from pathlib import Path

from mpi4py import MPI

import pytest

sys.path.insert(0, str(Path(__file__).parent))

# irksome adds a UFL type, so it must be imported before UFL processes any form (it raises
# IrksomeImportOrderException otherwise). Tests import it lazily, after other tests have built
# forms, so import it here, before any test runs, when it is installed.
try:
    import irksome  # noqa: F401
except ImportError:
    pass


@pytest.fixture(autouse=True)
def _collective_garbage_collection():
    """Collect garbage on all ranks together, never at a rank-local moment.

    Some objects (e.g. dolfinx's ``NonlinearProblem``, which Irksome steppers hold) end up in
    reference cycles and destroy their PETSc objects, which is collective, in ``__del__``. Left to
    the automatic collector that happens at a different moment on each rank, e.g. while one rank
    JIT-compiles a form and the other waits for it, and the two ranks deadlock.
    """
    gc.disable()
    try:
        yield
    finally:
        MPI.COMM_WORLD.Barrier()
        gc.collect()
        MPI.COMM_WORLD.Barrier()
        gc.enable()


@pytest.fixture(scope="session")
def _cell_model_cache(tmp_path_factory):
    """One folder, on every rank, for the code gotranx generates from the cell models."""
    path = tmp_path_factory.mktemp("cell_models") if MPI.COMM_WORLD.rank == 0 else None
    return MPI.COMM_WORLD.bcast(path, root=0)


@pytest.fixture
def shared_cell_models(monkeypatch, _cell_model_cache):
    """Generate each cell model's code once per session, not once per output folder.

    ToR-ORd takes about 10 s, and a test that builds a simulation from a fresh output folder
    would generate it again each time. The code is named after the hash of the ``.ode`` file and
    the scheme, so sharing it changes nothing else; the other caches stay in the output folder.
    """
    import beat.cli.cellmodel as cellmodel

    load = cellmodel.load_module

    def shared(cell, cache_dir, comm=MPI.COMM_WORLD):
        return load(cell, _cell_model_cache, comm)

    monkeypatch.setattr(cellmodel, "load_module", shared)
