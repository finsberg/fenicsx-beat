"""Fields by name: from the geometry file or a ``[fields.<name>]`` table."""

import logging

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from beat.cli.config import Config, ConfigError, FieldConfig
from beat.cli.fields import Field, lookup_field
from beat.cli.geometry import build_geometry
from beat.cli.overrides import physics_hash

LEGEND = {"a": 1, "b": 2}


@pytest.fixture
def shared(tmp_path):
    return MPI.COMM_WORLD.bcast(tmp_path, root=0)


def _build(folder, name, dx=0.0005, value=2.0, info=None):
    """A slab geometry file ``name`` in ``folder`` holding a P1 field ``celltype`` = value."""
    import cardiac_geometries as cg

    comm = MPI.COMM_WORLD
    recipe = folder / f"{name}.toml"
    if comm.rank == 0:
        recipe.write_text(
            f'[generator]\ntype = "slab"\nlx = 0.002\nly = 0.001\nlz = 0.0005\n'
            f'dx = {dx}\nunit = "m"\n',
        )
    comm.barrier()
    path = folder / f"{name}.h5"
    cg.build(recipe, folder / f"{name}_raw.h5", comm)
    g = cg.geometry.Geometry.from_file(comm=comm, path=folder / f"{name}_raw.h5")
    V = dolfinx.fem.functionspace(g.mesh, ("Lagrange", 1))
    field = dolfinx.fem.Function(V, name="celltype")
    field.x.array[:] = value
    g.additional_data = {"celltype": field}
    g.additional_data_info = {"celltype": info or {"values": dict(LEGEND)}}
    g.unit = "m"
    g.save(path)
    comm.barrier()
    return path


def _conf(**fields):
    return Config.model_validate(
        {
            "geometry": {"type": "file", "path": "x.h5"},
            "cell": {"ode_file": "m.ode"},
            "solver": {"dt": "0.1 ms", "end_time": "1 ms"},
            "fields": fields,
        },
    )


def _geo(path):
    from beat.cli.config import FileGeometry

    return build_geometry(FileGeometry(path=path), MPI.COMM_WORLD)


def test_field_from_the_geometry_file(shared):
    geo = _geo(_build(shared, "a", value=1.0))
    field = lookup_field("celltype", _conf(), geo, MPI.COMM_WORLD)
    assert isinstance(field, Field)
    assert field.source == "geometry"
    assert field.values == LEGEND
    assert np.allclose(field.function.x.array, 1.0)


def test_field_table_wins_over_the_geometry(shared, caplog):
    geo = _geo(_build(shared, "a", value=1.0))
    other = _build(shared, "b", value=2.0)
    conf = _conf(
        celltype={"file": str(other), "name": "celltype", "element": "P_1", "values": LEGEND},
    )
    with caplog.at_level(logging.INFO, logger="beat.cli.fields"):
        field = lookup_field("celltype", conf, geo, MPI.COMM_WORLD)
    assert field.source == "config"
    assert field.values == LEGEND
    assert np.allclose(field.function.x.array, 2.0)
    assert "[fields.celltype]" in caplog.text


def test_field_from_another_mesh_is_refused(shared):
    geo = _geo(_build(shared, "a"))
    other = _build(shared, "b", dx=0.00025)
    conf = _conf(celltype={"file": str(other), "name": "celltype", "element": "P_1", "unit": ""})
    with pytest.raises(ConfigError, match="does not belong to this mesh"):
        lookup_field("celltype", conf, geo, MPI.COMM_WORLD)


def test_values_outside_the_legend_are_refused(shared):
    geo = _geo(_build(shared, "a", value=1.5))
    with pytest.raises(ConfigError, match="celltype.*outside"):
        lookup_field("celltype", _conf(), geo, MPI.COMM_WORLD)


def test_the_legend_check_is_global(shared):
    """One rank's nodes may all be in the legend while another's are not: all must refuse."""
    geo = _geo(_build(shared, "a", value=1.0))
    field = geo.additional_data["celltype"]
    if MPI.COMM_WORLD.rank == MPI.COMM_WORLD.size - 1:
        field.x.array[0] = 1.5
    with pytest.raises(ConfigError, match="outside"):
        lookup_field("celltype", _conf(), geo, MPI.COMM_WORLD)


def test_unknown_field_is_refused(shared):
    geo = _geo(_build(shared, "a"))
    with pytest.raises(ConfigError, match="'nope'.*celltype"):
        lookup_field("nope", _conf(), geo, MPI.COMM_WORLD)


def test_a_meshtags_entry_is_not_a_field(shared):
    geo = _geo(_build(shared, "a"))
    geo.additional_data["tags"] = geo.cfun
    with pytest.raises(ConfigError, match="tags.*not a function"):
        lookup_field("tags", _conf(), geo, MPI.COMM_WORLD)


def test_a_field_table_needs_a_unit_values_or_description():
    with pytest.raises(ValueError, match="unit.*values.*description"):
        FieldConfig(file="f.h5", name="x", element="P_1")
    FieldConfig(file="f.h5", name="x", element="P_1", description="d")


def test_fields_file_is_in_the_physics_hash(shared):
    import toml
    from cli_helpers import minimal_config_dict

    from beat.cli.overrides import load_config

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        for name, content in {"a.h5": b"one", "b.h5": b"one", "c.h5": b"two"}.items():
            (shared / name).write_bytes(content)
        (shared / "slab.h5").write_bytes(b"geometry")
    comm.barrier()

    def conf(file=None):
        data = minimal_config_dict(shared)
        data["geometry"] = {"type": "file", "path": "slab.h5"}
        if file:
            data["fields"] = {
                "celltype": {"file": file, "name": "celltype", "element": "P_1", "unit": ""},
            }
        path = shared / "config.toml"
        if comm.rank == 0:
            path.write_text(toml.dumps(data))
        comm.barrier()
        c = load_config(path, environ={})
        comm.barrier()
        return c

    none = physics_hash(conf())
    a = physics_hash(conf("a.h5"))
    assert a != none
    assert physics_hash(conf("b.h5")) == a  # same content, another path
    assert physics_hash(conf("c.h5")) != a
    assert conf("a.h5").fields["celltype"].file == (shared / "a.h5").resolve()


def test_a_fields_description_is_not_physics(shared):
    import toml
    from cli_helpers import minimal_config_dict

    from beat.cli.overrides import load_config

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        (shared / "slab.h5").write_bytes(b"geometry")
        (shared / "a.h5").write_bytes(b"one")
    comm.barrier()

    def conf(**field):
        data = minimal_config_dict(shared) if comm.rank == 0 else None
        data = comm.bcast(data, root=0)
        data["geometry"] = {"type": "file", "path": "slab.h5"}
        data["fields"] = {"f": {"file": "a.h5", "name": "f", "element": "P_1", **field}}
        path = shared / "config.toml"
        if comm.rank == 0:
            path.write_text(toml.dumps(data))
        comm.barrier()
        c = load_config(path, environ={})
        comm.barrier()
        return c

    first = physics_hash(conf(description="a scaling"))
    assert physics_hash(conf(description="another description")) == first
