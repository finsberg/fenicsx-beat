"""Orthotropic conductivities in the CLI: sigma_in/sigma_en, a sheet axis, calibrate.normal."""

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl
from pydantic import ValidationError

from beat.cli.config import Config, ConfigError
from beat.cli.geometry import build_conductivity, build_geometry
from beat.cli.overrides import physics_hash
from beat.conductivities import get_harmonic_mean_conductivity


def config(fibers=None, ode="m.ode", **conductivity):
    geometry = {"type": "box_slab", "lx": 1.0, "ly": 1.0, "lz": 1.0, "dx": 1.0}
    if fibers is not None:
        geometry["fibers"] = fibers
    return Config.model_validate(
        {
            "geometry": geometry,
            "cell": {"ode_file": str(ode)},
            "solver": {"dt": "0.1 ms", "end_time": "1 ms"},
            "ep": {"conductivity": conductivity},
        },
    )


AXIS = {"type": "axis", "direction": "x", "sheet": "y"}
NORMAL = {"sigma_in": "0.05 S/m", "sigma_en": "0.1 S/m"}


def test_the_normal_pair_comes_together():
    with pytest.raises(ValidationError, match="sigma_en"):
        config(AXIS, sigma_in="0.05 S/m")
    with pytest.raises(ValidationError, match="differ"):
        config({"type": "axis", "direction": "x", "sheet": "x"})
    resolved = config(AXIS, **NORMAL).ep.conductivity.resolved()
    assert {"g_in", "g_en"} <= set(resolved)
    assert "g_in" not in config(AXIS).ep.conductivity.resolved()


def test_calibrate_normal_excludes_the_explicit_pair():
    calibrate = {"longitudinal": 0.6, "transverse": 0.3, "normal": 0.17}
    assert config(AXIS, calibrate=calibrate).ep.conductivity.calibrate.normal is not None
    with pytest.raises(ValidationError, match="sigma_in"):
        config(AXIS, calibrate=calibrate, **NORMAL)


def test_only_orthotropic_settings_move_the_physics_hash(tmp_path):
    ode = tmp_path / "m.ode"
    ode.write_text("states(v=0)\nexpressions()\ndv_dt = 0\n")
    axis_x = {"type": "axis", "direction": "x"}
    plain = physics_hash(config(axis_x, ode=ode))
    assert physics_hash(config({**axis_x, "sheet": None}, ode=ode)) == plain
    assert physics_hash(config(AXIS, ode=ode)) != plain
    assert physics_hash(config(axis_x, ode=ode, **NORMAL)) != plain
    iso = {"longitudinal": 0.6, "transverse": 0.3}
    calibrated = physics_hash(config(AXIS, ode=ode, calibrate=iso))
    assert physics_hash(config(AXIS, ode=ode, calibrate={**iso, "normal": 0.17})) != calibrated


def test_orthotropic_tensor_from_axis_fibers():
    """Fibres along x and sheets along y: the tensor is diag(s_l, s_t, s_n)."""
    conf = config(AXIS, preset="Niederer", **NORMAL)
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    M = build_conductivity(conf.ep, geo, conf.geometry.fibers)
    g = conf.ep.conductivity.resolved()
    s_l, s_t = get_harmonic_mean_conductivity(
        conf.ep.chi,
        g["g_il"],
        g["g_it"],
        g["g_el"],
        g["g_et"],
    )
    s_n, _ = get_harmonic_mean_conductivity(conf.ep.chi, g["g_in"], g["g_it"], g["g_en"], g["g_et"])
    volume = MPI.COMM_WORLD.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ufl.dx(domain=geo.mesh))),
        op=MPI.SUM,
    )
    entries = np.array(
        [
            [
                MPI.COMM_WORLD.allreduce(
                    dolfinx.fem.assemble_scalar(
                        dolfinx.fem.form(M[i, j] * ufl.dx(domain=geo.mesh)),
                    ),
                    op=MPI.SUM,
                )
                / volume
                for j in range(3)
            ]
            for i in range(3)
        ],
    )
    np.testing.assert_allclose(entries, np.diag([s_l, s_t, s_n]), rtol=1e-12, atol=1e-14)


def test_orthotropic_needs_sheets():
    for fibers, match in (
        ({"type": "isotropic"}, "isotropic"),
        ({"type": "axis", "direction": "x"}, "sheet"),
    ):
        conf = config(fibers, **NORMAL)
        geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
        with pytest.raises(ConfigError, match=match):
            build_conductivity(conf.ep, geo, conf.geometry.fibers)
