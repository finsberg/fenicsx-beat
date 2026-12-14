import importlib
import os
import subprocess
import sys
import textwrap

import pint
import pytest
from pydantic import BaseModel

import beat.units
from beat.cli.config import InvLength
from beat.conductivities import default_conductivities

try:
    # not a plain import: pulse is optional, and mypy (in CI, without it) must not resolve it
    importlib.import_module("pulse.units")

    have_pulse = True
except ImportError:  # pragma: no cover
    have_pulse = False


def test_ureg_is_the_application_registry():
    assert beat.units.ureg is pint.get_application_registry()


def test_config_quantities_combine_with_beat_quantities():
    class M(BaseModel):
        chi: InvLength

    chi = M(chi="1400 1/cm").chi
    g_il = default_conductivities("Niederer")["g_il"]
    ratio = g_il / chi
    assert isinstance(ratio, pint.Quantity)
    assert ratio.to("S/m * cm").magnitude == pytest.approx(0.17 / 1400.0)


STAND_IN = """
from typing import Annotated

import pint
from pint import Quantity
from pydantic_pint import PydanticPintQuantity, set_registry

set_registry(pint.get_application_registry())
Time = Annotated[Quantity, PydanticPintQuantity("ms")]
"""


def _run_in_subprocess(code: str, tmp_path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _compare(imports: tuple[str, str], modules: tuple[str, str]) -> str:
    """Import in the order `imports`, then parse a quantity in each of `modules`."""
    first, second = imports
    m1, m2 = modules
    return textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, ".")
        import {first}
        import {second}
        from pydantic import TypeAdapter

        import {m1}
        import {m2}

        a = TypeAdapter({m1}.Time).validate_python("2 s")
        b = TypeAdapter({m2}.Time).validate_python("3 ms")
        assert a._REGISTRY is b._REGISTRY, (a._REGISTRY, b._REGISTRY)
        assert (a + b).to("ms").magnitude == 2003.0
        """,
    )


@pytest.mark.skip_in_parallel  # the subprocess cannot initialise MPI under mpirun
@pytest.mark.parametrize("order", [("beat.cli.config", "other"), ("other", "beat.cli.config")])
def test_configs_imported_in_either_order_share_a_registry(tmp_path, order):
    (tmp_path / "other.py").write_text(STAND_IN)
    _run_in_subprocess(_compare(order, ("beat.cli.config", "other")), tmp_path)


@pytest.mark.skip_in_parallel
@pytest.mark.skipif(not have_pulse, reason="pulse is not importable")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "pulse still has its own UnitRegistry until its track P1 lands; when it does this "
        "passes unexpectedly, which fails the strict xfail: remove this marker then"
    ),
)
@pytest.mark.parametrize(
    "order",
    [("beat.cli.config", "pulse.cli.config"), ("pulse.cli.config", "beat.cli.config")],
)
def test_beat_and_pulse_configs_share_a_registry(tmp_path, order):
    _run_in_subprocess(_compare(order, ("beat.cli.config", "pulse.cli.config")), tmp_path)
