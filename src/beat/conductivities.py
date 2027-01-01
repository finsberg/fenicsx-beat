import logging
from typing import NamedTuple, overload

import dolfinx
import pint
import ufl

from .units import to_quantity, ureg

logger = logging.getLogger(__name__)


def get_dimension(u):
    try:
        dim = ufl.domain.find_geometric_dimension(u)
    except Exception as ex:
        try:
            dim = len(u)
        except Exception as ex2:
            logger.warning(ex)
            logger.warning(ex2)
            # Assume dimension is 3
            logger.warning("Assume dimension is 3")
            dim = 3

    return dim


def default_conductivities(name="Niederer") -> dict[str, pint.Quantity]:
    if name == "Niederer":
        return {
            "g_il": 0.17 * ureg("S/m"),
            "g_it": 0.019 * ureg("S/m"),
            "g_el": 0.62 * ureg("S/m"),
            "g_et": 0.24 * ureg("S/m"),
            "chi": 1400.0 * ureg("cm**-1"),
        }
    elif name == "Bishop":
        return {
            "g_il": 0.34 * ureg("S/m"),
            "g_it": 0.060 * ureg("S/m"),
            "g_el": 0.12 * ureg("S/m"),
            "g_et": 0.08 * ureg("S/m"),
            "chi": 1400.0 * ureg("cm**-1"),
        }
    elif name == "Potse":
        return {
            "g_il": 3.0 * ureg("mS/cm"),
            "g_it": 0.3 * ureg("mS/cm"),
            "g_el": 3.0 * ureg("mS/cm"),
            "g_et": 1.2 * ureg("mS/cm"),
            "chi": 800.0 * ureg("cm**-1"),
        }
    elif name == "Neic2017_wedge":
        # Wedge benchmark of Neic et al. 2017 (J. Comput. Phys. 346:191), CV 0.6 / 0.3 m/s
        return {
            "g_il": 0.16069 * ureg("S/m"),
            "g_it": 0.04258 * ureg("S/m"),
            "g_el": 0.625 * ureg("S/m"),
            "g_et": 0.236 * ureg("S/m"),
            "chi": 1400.0 * ureg("cm**-1"),
        }
    elif name == "Neic2017_wedge_bath":
        # The wedge in its 1 S/m bath, for define_augmented_conductivity_tensor
        return {**default_conductivities("Neic2017_wedge"), "g_b": 1.0 * ureg("S/m")}
    else:
        raise ValueError(f"Unknown conductivity tensor {name}")


class Conductivities(NamedTuple):
    s_l: float
    s_t: float


def get_harmonic_mean_conductivity(
    chi: pint.Quantity,
    g_il: float | pint.Quantity = 0.17,
    g_it: float | pint.Quantity = 0.019,
    g_el: float | pint.Quantity = 0.62,
    g_et: float | pint.Quantity = 0.24,
) -> tuple[float, float]:
    # Conductivities as defined by page 4339 of Niederer benchmark
    sigma_il = to_quantity(g_il, "S/m")
    sigma_it = to_quantity(g_it, "S/m")
    sigma_el = to_quantity(g_el, "S/m")
    sigma_et = to_quantity(g_et, "S/m")

    logger.info(
        f"Get harmonic mean conductivity: {g_il=} {g_it=} {g_el=} {g_et=} {chi=}",
    )

    # Compute monodomain approximation by taking harmonic mean in each
    # direction of intracellular and extracellular part
    def harmonic_mean(a, b):
        return a * b / (a + b)

    sigma_l = harmonic_mean(sigma_il, sigma_el)
    sigma_t = harmonic_mean(sigma_it, sigma_et)
    logger.info(
        f"Harmonic mean conductivities {sigma_l=} {sigma_t=}",
    )

    # Scale conductivities by 1/(chi)
    s_l = (sigma_l / chi).to("uA/mV").magnitude
    s_t = (sigma_t / chi).to("uA/mV").magnitude

    logger.info(
        f"Scaled harmonic mean conductivities {s_l=} {s_t=}",
    )
    return Conductivities(s_l, s_t)


def is_orthotropic(conductivities: dict) -> bool:
    """Whether ``conductivities`` give the sheet-normal direction its own conductivities
    (``g_in`` and ``g_en``), so that the tensor is orthotropic; without them the conductivity
    across the fibres is the same in every direction (transversely isotropic)."""
    given = [key for key in ("g_in", "g_en") if conductivities.get(key) is not None]
    if len(given) == 1:
        raise ValueError(f"{given[0]} needs its partner: give both g_in and g_en, or neither")
    return len(given) == 2


def conductivity_tensor(
    s_l: float | ufl.core.expr.Expr,
    s_t: float | ufl.core.expr.Expr,
    f0: dolfinx.fem.Constant | dolfinx.fem.Function,
    s_n: float | ufl.core.expr.Expr | None = None,
    s0: dolfinx.fem.Constant | dolfinx.fem.Function | None = None,
    n0: dolfinx.fem.Constant | dolfinx.fem.Function | None = None,
):
    r"""The conductivity tensor from the (monodomain) conductivities along the fibres ``s_l``,
    across them ``s_t`` and, optionally, along the sheet normal ``s_n``

    Without ``s_n`` it is transversely isotropic,
    :math:`s_l f_0 \otimes f_0 + s_t (I - f_0 \otimes f_0)`. With ``s_n`` it is orthotropic,
    :math:`s_l f_0 \otimes f_0 + s_t s_0 \otimes s_0 + s_n n_0 \otimes n_0`, with ``s_t``
    along the sheets ``s0`` (required) and ``s_n`` along ``n0``, by default
    :math:`f_0 \times s_0`. In 2D there is no sheet normal and ``s_n`` is not used.
    """
    dim = get_dimension(f0)
    if s_n is None:
        logger.info(f"Define conductivity tensor {s_l=} {s_t=} {dim=}")
        return s_l * ufl.outer(f0, f0) + s_t * (ufl.Identity(dim) - ufl.outer(f0, f0))
    if s0 is None:
        raise ValueError("an orthotropic conductivity tensor needs the sheet direction s0")
    logger.info(f"Define orthotropic conductivity tensor {s_l=} {s_t=} {s_n=} {dim=}")
    M = s_l * ufl.outer(f0, f0) + s_t * ufl.outer(s0, s0)
    if dim == 2:
        return M
    n = ufl.cross(f0, s0) if n0 is None else n0
    return M + s_n * ufl.outer(n, n)


_Direction = dolfinx.fem.Constant | dolfinx.fem.Function


# Two overloads, so that a call passing the conductivities as ``**dict[str, Quantity]`` (as
# ``default_conductivities`` returns them) type-checks: mypy would otherwise assume the dict could
# also fill ``s0``/``n0``, which are not quantities.
@overload
def define_conductivity_tensor(
    chi: pint.Quantity,
    f0: _Direction | None,
    g_il: float | pint.Quantity = ...,
    g_it: float | pint.Quantity = ...,
    g_el: float | pint.Quantity = ...,
    g_et: float | pint.Quantity = ...,
    *,
    g_in: float | pint.Quantity | None = ...,
    g_en: float | pint.Quantity | None = ...,
): ...


@overload
def define_conductivity_tensor(
    chi: pint.Quantity,
    f0: _Direction | None,
    g_il: float | pint.Quantity = ...,
    g_it: float | pint.Quantity = ...,
    g_el: float | pint.Quantity = ...,
    g_et: float | pint.Quantity = ...,
    *,
    g_in: float | pint.Quantity | None = ...,
    g_en: float | pint.Quantity | None = ...,
    s0: _Direction | None,
    n0: _Direction | None = ...,
): ...


def define_conductivity_tensor(
    chi: pint.Quantity,
    f0: dolfinx.fem.Constant | dolfinx.fem.Function | None,
    g_il: float | pint.Quantity = 0.17,
    g_it: float | pint.Quantity = 0.019,
    g_el: float | pint.Quantity = 0.62,
    g_et: float | pint.Quantity = 0.24,
    *,
    g_in: float | pint.Quantity | None = None,
    g_en: float | pint.Quantity | None = None,
    s0: dolfinx.fem.Constant | dolfinx.fem.Function | None = None,
    n0: dolfinx.fem.Constant | dolfinx.fem.Function | None = None,
):
    """The monodomain conductivity tensor, divided by ``chi``.

    The intra- (``g_i*``) and extracellular (``g_e*``) conductivities are combined by their
    harmonic mean in each direction: along the fibres ``f0`` (``*l``) and across them
    (``*t``). With ``g_in`` and ``g_en``, the conductivities along the sheet normal, the tensor
    is orthotropic: ``g_it``/``g_et`` then act along the sheets ``s0`` (required) and
    ``g_in``/``g_en`` along ``n0`` (by default ``f0 x s0``); see :func:`conductivity_tensor`.
    """
    if f0 is None:
        raise ValueError("f0 must be provided")
    s_l, s_t = get_harmonic_mean_conductivity(chi, g_il, g_it, g_el, g_et)
    if not is_orthotropic({"g_in": g_in, "g_en": g_en}):
        return conductivity_tensor(s_l, s_t, f0)
    assert g_in is not None and g_en is not None
    # The sheet normal's harmonic mean, computed as the "longitudinal" one of its pair
    s_n, _ = get_harmonic_mean_conductivity(chi, g_in, g_it, g_en, g_et)
    return conductivity_tensor(s_l, s_t, f0, s_n=s_n, s0=s0, n0=n0)
