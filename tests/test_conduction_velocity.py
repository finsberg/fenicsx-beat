import numpy as np
import pytest

import beat
from beat.conduction_velocity import (
    calibrate_conductivities,
    measure_conduction_velocity,
    scale_conductivities,
)
from beat.conductivities import get_harmonic_mean_conductivity

# A bistable (Nagumo) cell, dv/dt = -K (v - V_REST)(v - V_C)(v - V_PEAK), whose travelling wave
# has the speed sqrt(K D / 2) (V_PEAK + V_REST - 2 V_C) for the diffusivity D = s / C_m
V_REST, V_C, V_PEAK, K = -85.0, -60.0, 30.0, 1e-4
C_M = 0.01  # 1 uF/cm^2 in uF/mm^2


def bistable(states, t, parameters, dt):
    v = states[0]
    return (v - dt * K * (v - V_REST) * (v - V_C) * (v - V_PEAK))[None, :]


CELL = dict(fun=bistable, init_states=np.array([V_REST]), parameters=np.array([]), v_index=0)


def exact_speed(conductivities, direction):
    pair = {k: conductivities[k] for k in ("chi", "g_il", "g_it", "g_el", "g_et")}
    s_l, s_t = get_harmonic_mean_conductivity(**pair)
    if direction == "normal":
        s, _ = get_harmonic_mean_conductivity(
            conductivities["chi"],
            conductivities["g_in"],
            conductivities["g_it"],
            conductivities["g_en"],
            conductivities["g_et"],
        )
    else:
        s = s_l if direction == "longitudinal" else s_t
    return np.sqrt(K * (s / C_M) / 2) * (V_PEAK + V_REST - 2 * V_C)


@pytest.fixture
def bishop():
    return beat.conductivities.default_conductivities("Bishop")


@pytest.fixture
def orthotropic(bishop):
    """Bishop's, with half the transverse conductivities along the sheet normal."""
    return {**bishop, "g_in": 0.5 * bishop["g_it"], "g_en": 0.5 * bishop["g_et"]}


@pytest.mark.parametrize("direction", ["longitudinal", "transverse", "normal"])
def test_orthotropic_velocity_is_each_direction_s_own(orthotropic, direction):
    """With g_in and g_en, each wave converges to its own direction's exact speed, the
    normal one at the sheet normal's conductivity (measured: 5.2, 1.0 and 0.24 % off at
    dx 0.25, 0.1 and 0.05 mm, second order)."""
    exact = exact_speed(orthotropic, direction)
    errors = [
        abs(
            measure_conduction_velocity(
                conductivities=orthotropic,
                dx=dx,
                dt=0.01,
                direction=direction,
                **CELL,
            )
            / exact
            - 1.0,
        )
        for dx in (0.25, 0.1)
    ]
    assert errors[1] < errors[0]
    assert errors[1] < 0.015


def test_normal_direction_needs_orthotropic_conductivities(bishop):
    with pytest.raises(ValueError, match="orthotropic"):
        measure_conduction_velocity(conductivities=bishop, dx=0.25, direction="normal", **CELL)
    with pytest.raises(ValueError, match="orthotropic"):
        scale_conductivities(bishop, normal=2.0)
    with pytest.raises(ValueError, match="g_en"):
        measure_conduction_velocity(
            conductivities={**bishop, "g_in": bishop["g_it"]},
            dx=0.25,
            **CELL,
        )


def test_scale_conductivities_normal(orthotropic):
    scaled = scale_conductivities(orthotropic, longitudinal=2.0, transverse=3.0, normal=5.0)
    for key, factor in dict(g_il=2.0, g_el=2.0, g_it=3.0, g_et=3.0, g_in=5.0, g_en=5.0).items():
        assert np.isclose((scaled[key] / orthotropic[key]).to("").magnitude, factor)


def test_calibrate_reaches_three_targets(bishop):
    """From transversely isotropic conductivities, a normal target makes the result
    orthotropic, starting the normal pair from the transverse one."""
    targets = {"longitudinal": 0.15, "transverse": 0.08, "normal": 0.05}
    result = calibrate_conductivities(
        targets["longitudinal"],
        targets["transverse"],
        targets["normal"],
        conductivities=bishop,
        dx=0.1,
        dt=0.01,
        rtol=0.01,
        **CELL,
    )
    assert set(result.scales) == set(targets)
    for direction, target in targets.items():
        assert abs(result.velocities[direction] / target - 1.0) <= 0.01
    assert {"g_in", "g_en"} <= set(result.conductivities)


@pytest.mark.parametrize("direction", ["longitudinal", "transverse"])
def test_measured_velocity_converges_to_exact(bishop, direction):
    exact = exact_speed(bishop, direction)
    errors = [
        abs(
            measure_conduction_velocity(
                conductivities=bishop,
                dx=dx,
                dt=0.01,
                direction=direction,
                **CELL,
            )
            / exact
            - 1.0,
        )
        for dx in (0.25, 0.1)
    ]
    assert errors[1] < errors[0]
    assert errors[1] < 0.01


def test_scale_conductivities(bishop):
    scaled = scale_conductivities(bishop, longitudinal=2.0, transverse=3.0)
    for key, factor in dict(g_il=2.0, g_el=2.0, g_it=3.0, g_et=3.0, chi=1.0).items():
        assert np.isclose((scaled[key] / bishop[key]).to("").magnitude, factor)
    s_l, s_t = get_harmonic_mean_conductivity(**bishop)
    s_l2, s_t2 = get_harmonic_mean_conductivity(**scaled)
    assert np.isclose(s_l2, 2.0 * s_l) and np.isclose(s_t2, 3.0 * s_t)


def test_calibrate_reaches_the_targets(bishop):
    ureg = beat.units.ureg
    targets = {"longitudinal": 0.15, "transverse": 0.05}
    result = calibrate_conductivities(
        ureg.Quantity(0.15, "mm/ms"),
        targets["transverse"],
        conductivities=bishop,
        dx=0.1,
        dt=0.01,
        rtol=0.01,
        **CELL,
    )
    for direction, target in targets.items():
        assert abs(result.velocities[direction] / target - 1.0) <= 0.01
        # The wave is resolved, so the velocity goes as the square root of the conductivity
        expected = (target / exact_speed(bishop, direction)) ** 2
        assert np.isclose(result.scales[direction], expected, rtol=0.05)
    assert result.history[-1] == (result.scales, result.velocities)
    assert np.isclose(exact_speed(result.conductivities, "longitudinal"), 0.15, rtol=0.05)


def test_block_gives_zero(bishop):
    # No stimulus, no wave: the measurement stops early and reports a block
    c = measure_conduction_velocity(conductivities=bishop, dx=0.25, dt=0.01, amplitude=0.0, **CELL)
    assert c == 0.0


def test_calibrate_warns_when_not_converged(bishop):
    with pytest.warns(RuntimeWarning, match="did not reach"):
        result = calibrate_conductivities(
            0.15,
            0.05,
            conductivities=bishop,
            dx=0.25,
            dt=0.01,
            max_iterations=1,
            **CELL,
        )
    assert result.scales == {"longitudinal": 1.0, "transverse": 1.0}


def test_invalid_direction(bishop):
    with pytest.raises(ValueError, match="direction"):
        measure_conduction_velocity(conductivities=bishop, dx=0.25, direction="sheet", **CELL)
