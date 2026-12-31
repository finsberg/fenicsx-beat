"""Pydantic models for the ``beat`` CLI configuration file.

This module must not import dolfinx: it is used by ``beat validate-config`` and by the fast unit
tests. Everything with a physical unit is a pint quantity (``"<value> <unit>"`` in TOML).
"""

import logging
import math
from pathlib import Path
from typing import Annotated, Any, Literal, Union

import pint
from pint import Quantity
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    FiniteFloat,
    Tag,
    field_validator,
    model_validator,
)
from pydantic_pint import PydanticPintQuantity, set_registry

from ..units import ureg

logger = logging.getLogger(__name__)

# Share beat's registry so config quantities combine with quantities created elsewhere in beat.
set_registry(ureg)

Time = Annotated[Quantity, PydanticPintQuantity("ms")]
SigmaQ = Annotated[Quantity, PydanticPintQuantity("S/m")]
InvLength = Annotated[Quantity, PydanticPintQuantity("cm**-1")]
Capacitance = Annotated[Quantity, PydanticPintQuantity("uF/cm**2")]
#: A conduction velocity; a bare number is mm/ms
Velocity = Annotated[Quantity, PydanticPintQuantity("mm/ms", strict=False)]


def _positive(q: Quantity) -> Quantity:
    if not q.magnitude > 0:
        raise ValueError(f"must be positive, got {q}")
    return q


def _not_negative(q: Quantity) -> Quantity:
    if not q.magnitude >= 0:
        raise ValueError(f"must not be negative, got {q}")
    return q


PositiveTime = Annotated[Time, AfterValidator(_positive)]
PositiveVelocity = Annotated[Velocity, AfterValidator(_positive)]
#: A length that is not negative (a radius)
Length = Annotated[Quantity, PydanticPintQuantity("mm"), AfterValidator(_not_negative)]


class ConfigError(ValueError):
    """Invalid configuration (exit code 1)."""


def ms(q: Quantity) -> float:
    return float(q.to("ms").magnitude)


def _q(default: str) -> Quantity:
    """Type-only cast for a pint-quantity field's string-literal default.

    Every ``Time``/``SigmaQ``/``InvLength``/``Capacitance`` field is statically typed as
    ``pint.Quantity`` (via ``PydanticPintQuantity``), but its convenient default is a plain
    ``"<value> <unit>"`` string; pydantic-pint parses that string into a real ``Quantity`` at
    validation time because every model here sets ``validate_default=True``. mypy can't see
    through that runtime conversion, so this helper centralizes the one necessary lie ("this
    string is already a Quantity") in a single documented place instead of scattering
    ``# type: ignore`` comments across every field declaration. Always use it through
    ``default_factory=lambda: _q(...)`` (not ``default=_q(...)``) so each model instance gets
    its own validated value.
    """
    return default  # type: ignore[return-value]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


# --- geometry ---------------------------------------------------------------------------


class FromGeometryFibers(_Base):
    type: Literal["from_geometry"] = "from_geometry"


class AxisFibers(_Base):
    type: Literal["axis"] = "axis"
    direction: Literal["x", "y", "z"] = "x"
    sheet: Literal["x", "y", "z"] | None = Field(
        default=None,
        description="Sheet direction, for orthotropic conductivities (ep.conductivity "
        "sigma_in/sigma_en or calibrate.normal); the sheet normal is fibers x sheet",
    )

    @model_validator(mode="after")
    def _sheet_across(self) -> "AxisFibers":
        if self.sheet is not None and self.sheet == self.direction:
            raise ValueError("geometry.fibers.sheet must differ from geometry.fibers.direction")
        return self


class IsotropicFibers(_Base):
    type: Literal["isotropic"] = "isotropic"


FibersConfig = Annotated[
    Union[FromGeometryFibers, AxisFibers, IsotropicFibers],
    Field(discriminator="type"),
]


def _check_length_unit(v: str) -> str:
    try:
        dim = ureg.Quantity(1, v).dimensionality
    except pint.errors.PintError as e:
        raise ValueError(f"geometry.unit must be a valid unit, got {v!r}: {e}") from e
    if dim != ureg.Quantity(1, "m").dimensionality:
        raise ValueError(f"geometry.unit must be a length unit, got {v!r}")
    return v


class _GeometryBase(_Base):
    unit: str = Field(default="mm", description="Length unit of the mesh coordinates")
    folder: Path = Field(
        default=Path("geometry"),
        description="type=folder: folder to read. Generated types (slab, lv_ellipsoid, "
        "biv_ellipsoid, ukb): cache root, each mesh is cached in its own <hash>/ subfolder",
    )

    @field_validator("unit")
    @classmethod
    def _is_length(cls, v: str) -> str:
        return _check_length_unit(v)

    def generator_kwargs(self) -> dict[str, Any]:
        return self.model_dump(exclude={"type", "unit", "folder", "fibers"})


class FolderGeometry(_GeometryBase):
    type: Literal["folder"] = "folder"
    fibers: FibersConfig = Field(default_factory=FromGeometryFibers)


class FileGeometry(_GeometryBase):
    """A cardiac-geometriesx geometry file, optionally built from a recipe.

    With a `recipe` the file is built (or rebuilt, when the recipe or a file it reads changed)
    by `beat geometry` and `beat run`, and `beat run --no-prepare` refuses a stale one. The
    file's own length unit is the truth: `unit` need not be given, and a `unit` that differs
    from the file's is warned about and ignored.
    """

    type: Literal["file"] = "file"
    path: Path = Field(description="The geometry file (.h5), relative to the config's folder")
    recipe: Path | None = Field(
        default=None,
        description="A cardiac-geometriesx recipe (TOML), relative to the config's folder. The "
        "file at `path` is built from it by `beat geometry` when missing or out of date",
    )
    unit: str | None = Field(  # type: ignore[assignment]
        default=None,
        description="Length unit of the mesh coordinates. Unset: the file's own, which is used "
        "in any case (a different value here only gives a warning)",
    )
    fibers: FibersConfig = Field(default_factory=FromGeometryFibers)

    @field_validator("unit")
    @classmethod
    def _is_length(cls, v: str | None) -> str | None:  # type: ignore[override]
        return None if v is None else _check_length_unit(v)


class IntervalGeometry(_GeometryBase):
    type: Literal["interval"] = "interval"
    length: float = Field(default=10.0, gt=0, description="Cable length (geometry.unit)")
    dx: float = Field(default=0.1, gt=0, description="Element size (geometry.unit)")
    fibers: FibersConfig = Field(default_factory=IsotropicFibers)


class RectangleGeometry(_GeometryBase):
    type: Literal["rectangle"] = "rectangle"
    lx: float = Field(default=1.0, gt=0)
    ly: float = Field(default=1.0, gt=0)
    dx: float = Field(default=0.05, gt=0)
    fibers: FibersConfig = Field(default_factory=IsotropicFibers)


class BoxSlabGeometry(_GeometryBase):
    """Structured tetrahedral box (beat.geometry.get_3D_slab_mesh); no gmsh needed."""

    type: Literal["box_slab"] = "box_slab"
    lx: float = Field(default=20.0, gt=0)
    ly: float = Field(default=7.0, gt=0)
    lz: float = Field(default=3.0, gt=0)
    dx: float = Field(default=0.5, gt=0)
    fibers: FibersConfig = Field(default_factory=AxisFibers)


class _FiberAngles(_GeometryBase):
    fiber_angle_endo: float = 60.0
    fiber_angle_epi: float = -60.0
    fiber_space: str = "P_1"
    fibers: FibersConfig = Field(default_factory=FromGeometryFibers)


class SlabGeometry(_FiberAngles):
    type: Literal["slab"] = "slab"
    lx: float = 20.0
    ly: float = 7.0
    lz: float = 3.0
    dx: float = 1.0


class LVEllipsoidGeometry(_FiberAngles):
    type: Literal["lv_ellipsoid"] = "lv_ellipsoid"
    r_short_endo: float = 7.0
    r_short_epi: float = 10.0
    r_long_endo: float = 17.0
    r_long_epi: float = 20.0
    psize_ref: float = 3.0
    mu_apex_endo: float = -math.pi
    mu_base_endo: float = -1.2722641256100204
    mu_apex_epi: float = -math.pi
    mu_base_epi: float = -1.318116071652818


class BiVEllipsoidGeometry(_FiberAngles):
    type: Literal["biv_ellipsoid"] = "biv_ellipsoid"
    char_length: float = 0.5


class UKBGeometry(_FiberAngles):
    type: Literal["ukb"] = "ukb"
    mode: int = -1
    std: float = 1.5
    case: Literal["ED", "ES"] = "ED"
    char_length_max: float = 5.0
    char_length_min: float = 5.0
    clipped: bool = False


GENERATED_GEOMETRY_TYPES = ("slab", "lv_ellipsoid", "biv_ellipsoid", "ukb")

GeometryConfig = Annotated[
    Union[
        FolderGeometry,
        FileGeometry,
        IntervalGeometry,
        RectangleGeometry,
        BoxSlabGeometry,
        SlabGeometry,
        LVEllipsoidGeometry,
        BiVEllipsoidGeometry,
        UKBGeometry,
    ],
    Field(discriminator="type"),
]

# --- electrophysiology ------------------------------------------------------------------


class CalibrateConfig(_Base):
    """Conductivities tuned so that plane waves along and across the fibres travel at the
    target velocities on a slab with the mesh's resolution (cubes as large as those of a
    structured mesh of the same mean edge length), with
    beat.conduction_velocity.calibrate_conductivities. The result is cached in
    `<output.folder>/calibration/`, keyed by everything it depends on."""

    longitudinal: Velocity = Field(
        description="Target conduction velocity along the fibres (a bare number is mm/ms)",
    )
    transverse: Velocity = Field(
        description="Target conduction velocity across the fibres, along the sheets if normal "
        "is given (a bare number is mm/ms)",
    )
    normal: Velocity | None = Field(
        default=None,
        description="Target conduction velocity along the sheet normal (a bare number is "
        "mm/ms): the conductivities become orthotropic. Without it the velocity across the "
        "fibres is the same in every direction",
    )
    start: Literal["Niederer", "Bishop"] = Field(
        default="Niederer",
        description="Literature set the calibration starts from and scales",
    )
    rtol: float = Field(default=0.02, gt=0, description="Relative tolerance on the velocities")


class ConductivityConfig(_Base):
    preset: Literal["Niederer", "Bishop"] | None = Field(
        default=None,
        description="Literature set from beat.conductivities.default_conductivities; "
        "explicit sigma_* override it field by field",
    )
    sigma_il: SigmaQ | None = None
    sigma_it: SigmaQ | None = None
    sigma_el: SigmaQ | None = None
    sigma_et: SigmaQ | None = None
    sigma_in: SigmaQ | None = Field(
        default=None,
        description="Intracellular conductivity along the sheet normal: with sigma_en, the "
        "conductivities are orthotropic and sigma_it/sigma_et act along the sheets",
    )
    sigma_en: SigmaQ | None = Field(
        default=None,
        description="Extracellular conductivity along the sheet normal (with sigma_in)",
    )
    calibrate: CalibrateConfig | None = Field(
        default=None,
        description="Tune the conductivities to target velocities instead (excludes preset "
        "and sigma_*)",
    )

    @model_validator(mode="after")
    def _calibrate_alone(self) -> "ConductivityConfig":
        if self.calibrate is None:
            return self
        given = [
            name
            for name in (
                "preset",
                "sigma_il",
                "sigma_it",
                "sigma_el",
                "sigma_et",
                "sigma_in",
                "sigma_en",
            )
            if getattr(self, name) is not None
        ]
        if given:
            raise ValueError(
                f"ep.conductivity.calibrate computes the conductivities; remove "
                f"{', '.join(given)} (calibrate.start chooses the set it starts from)",
            )
        return self

    @model_validator(mode="after")
    def _normal_pair(self) -> "ConductivityConfig":
        if (self.sigma_in is None) != (self.sigma_en is None):
            raise ValueError("ep.conductivity: give both sigma_in and sigma_en, or neither")
        return self

    def resolved(self) -> dict[str, Quantity]:
        """The conductivities ``g_il``, ``g_it``, ``g_el``, ``g_et`` of the preset and sigma_*,
        and ``g_in``, ``g_en`` when sigma_in and sigma_en are given (orthotropic).

        Not for a calibrated set: those are computed
        (:func:`beat.cli.calibration.conductivities`).
        """
        from ..conductivities import default_conductivities

        if self.calibrate is not None:
            raise ConfigError(
                "ep.conductivity.calibrate: the conductivities are computed by the "
                "calibration, not resolved from the config",
            )
        values = default_conductivities(self.preset or "Niederer")
        out = {k: values[k] for k in ("g_il", "g_it", "g_el", "g_et")}
        for short in ("il", "it", "el", "et", "in", "en"):
            explicit = getattr(self, f"sigma_{short}")
            if explicit is not None:
                out[f"g_{short}"] = explicit
        return out


class EPConfig(_Base):
    chi: InvLength = Field(
        default_factory=lambda: _q("1400 cm**-1"),
        description="Surface to volume ratio",
    )
    C_m: Capacitance = Field(
        default_factory=lambda: _q("1 uF/cm**2"),
        description="Membrane capacitance",
    )
    conductivity: ConductivityConfig = Field(default_factory=ConductivityConfig)


# --- cell model -------------------------------------------------------------------------


class SteadyStateConfig(_Base):
    num_beats: int = Field(default=20, ge=1)
    BCL: Time = Field(default_factory=lambda: _q("1000 ms"))
    dt: Time = Field(default_factory=lambda: _q("0.05 ms"))
    track: list[str] = Field(default_factory=list, description="States to record")


ENDO_MARKERS_DEFAULT = (
    'Facet markers of the endocardium. Default: ["ENDO"] if present, else ["LV_ENDO", '
    '"RV_ENDO"] (UKB) if present, else ["LV", "RV"] (BiV ellipsoid)'
)


class FieldLayers(_Base):
    """Each node's region from a categorical field: the regions are the names of its legend."""

    source: Literal["field"] = "field"
    field: str = Field(
        description="Name of a categorical scalar P1 field (a `[fields.<name>]` table or the "
        "geometry's); its legend (`values`) names the regions",
    )


class RuleLayers(_Base):
    """Each node's region computed by a rule: `transmural` gives `endo`, `mid` and `epi`."""

    source: Literal["rule"] = "rule"
    rule: Literal["transmural"] = "transmural"
    endo_size: float = Field(default=0.3, ge=0, le=1)
    epi_size: float = Field(default=0.3, ge=0, le=1)
    endo_markers: list[str] | None = Field(
        default=None,
        description=ENDO_MARKERS_DEFAULT,
    )
    epi_marker: str = "EPI"


class CellTagLayers(_Base):
    """Each node's region from the geometry's cell tags, the regions named after their markers."""

    source: Literal["cell_tags"] = "cell_tags"


LayersConfig = Annotated[
    Union[FieldLayers, RuleLayers, CellTagLayers],
    Field(discriminator="source"),
]

TRANSMURAL_REGIONS = ("mid", "endo", "epi")  # marker values 0, 1, 2 (expand_layer defaults)

# Clinical (endo -> mid -> epi) order used only when *displaying* allowed region names in
# error messages; `TRANSMURAL_REGIONS`/`region_names()` keep marker-value order (0, 1, 2) for
# downstream consumers that iterate regions by marker index.
_REGION_DISPLAY_ORDER = {"endo": 0, "mid": 1, "epi": 2}


def _display_regions(names: "list[str]") -> "list[str]":
    return sorted(names, key=lambda n: (_REGION_DISPLAY_ORDER.get(n, 99), n))


class RegionConfig(_Base):
    parameters: dict[str, float] = Field(default_factory=dict)


class CellConfig(_Base):
    ode_file: Path = Field(description="Path to the gotranx .ode cell model")
    scheme: str = Field(
        default="rush_larsen_2",
        description="gotranx scheme that steps the cell model "
        "(default rush_larsen_2, second order)",
    )
    stiff_states: list[str] = Field(
        default_factory=list,
        description="States given the exponential (Rush-Larsen) update; only for the hybrid_* "
        "schemes",
    )
    v_name: str = Field(default="v", description="Name of the transmembrane potential state")
    parameters: dict[str, float] = Field(
        default_factory=dict,
        description="Parameter overrides for every region; `[cell.regions.<name>]` overrides "
        "them per region",
    )
    steady_state: SteadyStateConfig | None = Field(
        default=None,
        description="If set, pre-pace a single cell of each region to steady state before the "
        "tissue run",
    )
    layers: LayersConfig | None = Field(
        default=None,
        description="Where each node's region comes from: a categorical field, a rule or the "
        "cell tags. Without it the tissue is one region, `tissue`",
    )
    regions: dict[str, RegionConfig] = Field(
        default_factory=dict,
        description="Parameter overrides per region, by the region's name",
    )

    def region_names(self) -> list[str] | None:
        """The regions' names in marker order, or ``None`` when only the mesh knows them (a
        field's legend, the cell tags)."""
        if self.layers is None:
            return ["tissue"]
        if self.layers.source == "rule":
            return list(TRANSMURAL_REGIONS)
        return None

    @model_validator(mode="before")
    @classmethod
    def _refuse_removed_forms(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        layers = data.get("layers")
        if isinstance(layers, dict) and "method" in layers:
            raise ValueError(
                'cell.layers.method was removed: write `source = "rule"`, '
                '`rule = "transmural"` for \'transmural\', `source = "cell_tags"` for '
                "'cell_markers' (the regions are named after the cell markers) and leave "
                "[cell.layers] out for 'none'",
            )
        parameters = data.get("parameters")
        if isinstance(parameters, dict):
            tables = sorted(p for p, v in parameters.items() if isinstance(v, dict))
            if tables:
                raise ValueError(
                    f"cell.parameters {tables} are tables; a parameter is a number. Per-node "
                    'values come from regions: [cell.layers] source = "field" and '
                    "[cell.regions.<name>]",
                )
        return data

    @field_validator("stiff_states")
    @classmethod
    def _canonical_stiff_states(cls, value: list[str]) -> list[str]:
        # Sorted, so the order a user lists them in changes neither the codegen/steady-state
        # cache names nor the physics hash (gotranx treats them as a set).
        duplicates = sorted({s for s in value if value.count(s) > 1})
        if duplicates:
            raise ValueError(f"duplicate states {duplicates}")
        return sorted(value)

    @model_validator(mode="after")
    def _check_stiff_states(self) -> "CellConfig":
        if self.stiff_states and not self.scheme.startswith("hybrid_"):
            raise ValueError(
                f"cell.stiff_states is only used by the hybrid_* schemes, not cell.scheme = "
                f"{self.scheme!r}",
            )
        return self

    @model_validator(mode="after")
    def _check_regions(self) -> "CellConfig":
        if self.layers is None:
            if self.regions:
                raise ValueError("cell.regions requires [cell.layers]")
            return self
        if not isinstance(self.layers, RuleLayers):
            return self  # a field's legend or the cell tags: checked when the mesh is read
        allowed = list(TRANSMURAL_REGIONS)
        unknown = sorted(set(self.regions) - set(allowed))
        if unknown:
            raise ValueError(
                f"Unknown cell.regions {unknown}; allowed for rule = "
                f"{self.layers.rule!r}: {', '.join(_display_regions(allowed))}",
            )
        return self


# --- activation -------------------------------------------------------------------------


def _check_current_density(v: str, dims: tuple[int, ...] = (2, 3)) -> str:
    """Check ``v`` is a current per length**k for some k in ``dims``.

    The effective stimulus dimension (see ``beat.stimulation.compute_effective_dim``) is only
    ever 2 (facets, the membrane) or 3 (cells), so a current per length (k = 1) is never valid.
    """
    try:
        q = ureg.Quantity(v)
    except pint.errors.PintError as e:
        raise ValueError(f"amplitude must be a valid quantity, got {v!r}: {e}") from e
    current = ureg.Quantity(1, "uA").dimensionality
    for k in dims:
        if q.dimensionality == current / ureg.Quantity(1, "cm").dimensionality ** k:
            return v
    expected = " or ".join(f"uA/cm**{k}" for k in dims)
    raise ValueError(f"amplitude must be a current density (e.g. {expected}), got {v!r}")


class FootConfig(_Base):
    """The exponential foot current (beat.reaction_eikonal.ExponentialFoot) that starts the
    action potential at each node's activation time. Read by `method = "eikonal"`."""

    A: float = Field(default=0.91, description="Amplitude (mV)")
    tau_F: PositiveTime = Field(
        default_factory=lambda: _q("0.25 ms"),
        description="Time constant",
    )
    V_th: float = Field(default=-30.0, description="The foot stops at this potential (mV)")
    duration: PositiveTime = Field(
        default_factory=lambda: _q("5 ms"),
        description="Longest time the foot is on",
    )


class _SourceBase(_Base):
    time: Time = Field(
        default_factory=lambda: _q("0 ms"),
        description="When the source starts, after the start of each beat",
    )


class BoxSource(_SourceBase):
    """The cells wholly inside a box."""

    type: Literal["box"] = "box"
    min: list[FiniteFloat] = Field(min_length=1, description="Lower corner, in the mesh unit")
    max: list[FiniteFloat] = Field(min_length=1, description="Upper corner, in the mesh unit")

    @model_validator(mode="after")
    def _check_box(self) -> "BoxSource":
        if len(self.min) != len(self.max):
            raise ValueError("box min and max must have the same length")
        if any(a >= b for a, b in zip(self.min, self.max)):
            raise ValueError("box requires min < max in every coordinate")
        return self


class PointSource(_SourceBase):
    """The cells whose midpoint is within `radius` of a point, and always the nearest cell."""

    type: Literal["point"] = "point"
    point: list[FiniteFloat] = Field(min_length=1, description="Position, in the mesh unit")
    radius: Length = Field(
        default_factory=lambda: _q("0 mm"),
        description="Radius around the point; 0 is one cell",
    )


class MarkerSource(_SourceBase):
    """The facets or the cells with a marker."""

    type: Literal["marker"] = "marker"
    marker: str = Field(description="Facet or cell marker name from the geometry")


class RandomEndocardialSource(_SourceBase):
    """Random endocardial points, each with a random delay (a crude Purkinje network)."""

    type: Literal["random_endocardial"] = "random_endocardial"
    markers: list[str] | None = Field(
        default=None,
        min_length=1,
        description=ENDO_MARKERS_DEFAULT,
    )
    num_points: int = Field(default=200, ge=1)
    delay_range: tuple[Time, Time] = Field(
        default_factory=lambda: (_q("0 ms"), _q("4 ms")),
        description="Range of the points' delays, added to `time`. Under eikonal a point that the "
        "wave from the others reaches first still keeps its own delay",
    )
    seed: int = 0
    tol: float = Field(
        default=1.0,
        gt=0,
        description="The cells whose midpoint is within this distance of a point along every axis "
        "start with it, in the mesh unit",
    )

    @field_validator("delay_range")
    @classmethod
    def _is_ordered(cls, v: tuple[Quantity, Quantity]) -> tuple[Quantity, Quantity]:
        if ms(v[0]) > ms(v[1]):
            raise ValueError(f"the smallest delay comes first, got [{v[0]}, {v[1]}]")
        return v


class AnteriorRegion(_Base):
    region: str = Field(description="Cell marker whose volume centroid is the anterior point")


class AnteriorPoint(_Base):
    point: list[FiniteFloat] = Field(
        min_length=3,
        max_length=3,
        description="The anterior point, in the mesh unit",
    )


class DurrerSource(_SourceBase):
    """The endocardial activation of both ventricles from Durrer's early sites
    (beat.activation_sequence.EndocardialActivation)."""

    type: Literal["durrer"] = "durrer"
    anterior: AnteriorRegion | AnteriorPoint = Field(
        description="What lies in front of the heart, such as the pulmonary valve: "
        "`{ region = ... }` or `{ point = [...] }`",
    )
    velocity: PositiveVelocity = Field(
        default_factory=lambda: _q("2 mm/ms"),
        description="Conduction velocity along the endocardium (a bare number is mm/ms)",
    )
    max_height: float = Field(
        default=0.85,
        gt=0,
        description="Endocardium above this height (0 at the apex, 1 at the base) is not a source",
    )
    cells: Literal["myocardium", "all"] = Field(
        default="myocardium",
        description="'myocardium' leaves out the endocardial facets that belong to no cell of the "
        "myocardium, only to a valve region or a bath",
    )


class FieldSource(_SourceBase):
    """Each point starts at the time a field gives."""

    type: Literal["field"] = "field"
    field: str = Field(
        description="Name of a scalar P1 field of times (a `[fields.<name>]` table or the "
        "geometry's), in ms unless its `unit` says otherwise",
    )


Source = Annotated[
    Union[
        BoxSource,
        PointSource,
        MarkerSource,
        RandomEndocardialSource,
        DurrerSource,
        FieldSource,
    ],
    Field(discriminator="type"),
]


class EikonalVelocity(_Base):
    fibre: PositiveVelocity = Field(
        description="Conduction velocity along the fibres (a bare number is mm/ms). Alone it "
        "needs isotropic fibres",
    )
    sheet: PositiveVelocity | None = Field(
        default=None,
        description="Conduction velocity along the sheets",
    )
    normal: PositiveVelocity | None = Field(
        default=None,
        description="Conduction velocity along the sheet normal. Default: `sheet`",
    )


class EikonalConfig(_Base):
    """Read only by `method = "eikonal"`."""

    velocity: EikonalVelocity
    latency: Time = Field(
        default_factory=lambda: _q("0 ms"),
        description="Added to every time the eikonal solve gives (not to a `field` source's)",
    )


class ActivationConfig(_Base):
    """How the tissue is activated. Without this table only the cell model's own stimulus, if it
    has one, activates it.

    The keys of the methods not in use are allowed and ignored, so that `method` alone switches
    between them.
    """

    file: Path | None = Field(
        default=None,
        description="A recipe with the sources (`[[source]]`, `[eikonal]`) in a file of its own, "
        "relative to the config's folder, for configs that share them. Not with `source` or "
        "`eikonal`",
    )
    source: list[Source] = Field(
        default_factory=list,
        description="The `[[activation.source]]` tables: where and when the tissue is activated. "
        "stimulus and eikonal need at least one, or `file`",
    )
    eikonal: EikonalConfig | None = Field(
        default=None,
        description="eikonal: the velocities. Required unless the only source is a `field`",
    )
    method: Literal["stimulus", "eikonal", "prescribed"] = Field(
        description="stimulus = a current in the PDE from the sources; eikonal = a foot "
        "current in the cells at the times of an eikonal solve from them; prescribed = the cell "
        "model's own stimulus, at the times of the field `times`",
    )
    start: Time = Field(
        default_factory=lambda: _q("0 ms"),
        description="When the first beat starts; added to every source's and field's time",
    )
    period: PositiveTime | None = Field(
        default=None,
        description="If set, activate again every period",
    )
    amplitude: str | None = Field(
        default=None,
        description="stimulus: current density of every source. uA/cm**3 for box, point, "
        "random_endocardial and a marker on cells, uA/cm**2 for a marker on facets (required, "
        "for any mesh dimension); durrer and field sources take uA/cm**2 of membrane, 40 by "
        "default, or uA/cm**3",
    )
    duration: PositiveTime = Field(
        default_factory=lambda: _q("2 ms"),
        description="stimulus: how long each source is on",
    )
    foot: FootConfig = Field(
        default_factory=FootConfig,
        description="eikonal: the foot current",
    )
    times: str | None = Field(
        default=None,
        description="prescribed: name of a scalar P1 field of activation times (a "
        "`[fields.<name>]` table or the geometry's). Required by prescribed",
    )
    start_parameter: str | None = Field(
        default=None,
        description="prescribed: the cell model's parameter for the start of its stimulus. "
        "Default: found by name",
    )
    period_parameter: str | None = Field(
        default=None,
        description="prescribed: the cell model's parameter for the period of its stimulus. "
        "Default: found by name",
    )

    @field_validator("amplitude")
    @classmethod
    def _is_current_density(cls, v: str | None) -> str | None:
        return None if v is None else _check_current_density(v)

    @model_validator(mode="after")
    def _check_method(self) -> "ActivationConfig":
        if self.file is not None and (self.source or self.eikonal is not None):
            raise ValueError(
                "activation.file names a recipe with its own sources: remove it, or the "
                "[[activation.source]] and [activation.eikonal] tables",
            )
        if self.method == "prescribed":
            if self.times is None:
                raise ValueError('activation.times is required by method = "prescribed"')
            return self
        if self.file is None and not self.source:
            raise ValueError(
                f'method = "{self.method}" needs sources: [[activation.source]] tables, or '
                "activation.file",
            )
        key, duration = (
            ("duration", self.duration)
            if self.method == "stimulus"
            else ("foot.duration", self.foot.duration)
        )
        if self.period is not None and self.period <= duration:
            raise ValueError(
                f"activation.period ({self.period}) must be larger than activation.{key} "
                f"({duration})",
            )
        return self

    def starts_ms(self, t_end_ms: float) -> list[float]:
        """The start of every beat begun before ``t_end_ms`` (at least the first)."""
        start = ms(self.start)
        if self.period is None:
            return [start]
        period = ms(self.period)
        n = max(1, math.ceil((t_end_ms - start) / period))
        return [start + k * period for k in range(n)]


# --- solver -----------------------------------------------------------------------------


class ThetaPDE(_Base):
    type: Literal["theta"] = "theta"
    theta: float = Field(default=0.5, ge=0, le=1, description="PDE theta-scheme parameter")
    linear_solver: Literal["direct", "iterative"] = Field(
        default="iterative",
        description="'iterative' (the default since beat 0.17): conjugate gradients with an "
        "algebraic multigrid (BoomerAMG) preconditioner, warm-started from the previous step. "
        "'direct': an LU factorization (MUMPS), the default of beat <= 0.16",
    )
    lump_mass: bool = Field(
        default=False,
        description="Lump the mass matrix (row sums on the diagonal), as openCARP and CARPentry "
        "do by default, e.g. to compare with them like for like. Applies to the mass term only. "
        "The default, the consistent mass matrix, is more accurate on coarse meshes: with lumping, "
        "activation is later there (Niederer et al. 2011, doi:10.1098/rsta.2011.0139, Sec. 6)",
    )


class IrksomePDE(_Base):
    type: Literal["irksome"] = "irksome"
    tableau: str = Field(default="RadauIIA", description="Irksome Butcher tableau class name")
    stages: int = Field(default=1, ge=1)
    linear_solver: Literal["direct", "iterative"] = "direct"
    lump_mass: bool = Field(
        default=False,
        description="Not supported by the irksome PDE: only false is accepted. Use type = "
        "'theta' to lump the mass matrix",
    )

    @field_validator("lump_mass")
    @classmethod
    def _no_lumping(cls, value: bool) -> bool:
        if value:
            raise ValueError(
                "lump_mass is not supported by the irksome PDE; use solver.pde.type = 'theta'",
            )
        return value


class NoPDE(_Base):
    """No diffusion: the cells are stepped on their own. For `[activation] method = "eikonal"`
    (reaction-eikonal without the PDE), `"prescribed"` or the cell model's own stimulus."""

    type: Literal["none"] = "none"


def _pde_type(value: Any) -> str:
    """The PDE's ``type``, "theta" when a [solver.pde] table leaves it out.

    So that ``--set solver.pde.linear_solver=direct`` alone changes the default (theta) PDE.
    """
    if isinstance(value, dict):
        return value.get("type", "theta")
    return getattr(value, "type", "theta")


PDEConfig = Annotated[
    Union[
        Annotated[ThetaPDE, Tag("theta")],
        Annotated[IrksomePDE, Tag("irksome")],
        Annotated[NoPDE, Tag("none")],
    ],
    Discriminator(_pde_type),
]


class DolfinODE(_Base):
    type: Literal["dolfin"] = "dolfin"
    backend: Literal["numpy", "c"] = Field(
        default="numpy",
        description="How the cell model is stepped: 'numpy' (the generated Python module) or "
        "'c' (beat's compiled C step, needs a C compiler; not physics: the result agrees to "
        "round-off)",
    )
    threads: int = Field(
        default=1,
        ge=1,
        description="OpenMP threads of the C step (needs backend = 'c' and OpenMP); the result "
        "does not depend on the thread count",
    )

    @model_validator(mode="after")
    def _check_threads(self) -> "DolfinODE":
        if self.threads > 1 and self.backend != "c":
            raise ValueError(f"threads = {self.threads} needs backend = 'c', not {self.backend!r}")
        return self


class IrksomeODE(_Base):
    type: Literal["irksome"] = "irksome"
    tableau: str = "RadauIIA"
    stages: int = Field(default=1, ge=1)


class ExternalOperatorODE(_Base):
    type: Literal["external_operator"] = "external_operator"


ODEBackendConfig = Annotated[
    Union[DolfinODE, IrksomeODE, ExternalOperatorODE],
    Field(discriminator="type"),
]


class SolverConfig(_Base):
    dt: Time = Field(default_factory=lambda: _q("0.05 ms"))
    splitting: Literal["godunov", "strang"] = Field(
        default="strang",
        description="Operator splitting: 'godunov' (first order) or 'strang' (second order with "
        "a second-order cell.scheme and solver.pde.theta = 0.5)",
    )
    merge_half_steps: bool | None = Field(
        default=None,
        description="Merge consecutive Strang ODE half-steps: still second order at Godunov's cost "
        "per step, with a larger error than plain Strang at the same dt. The state is "
        "synchronized at every save and checkpoint. Default: true for splitting = 'strang', "
        "false for 'godunov'",
    )
    end_time: Time | None = Field(
        default=None,
        description="Simulated end time. Give either this or num_beats and BCL",
    )
    num_beats: int | None = Field(
        default=None,
        ge=1,
        description="Run length in beats: end time = num_beats x BCL",
    )
    BCL: Time | None = Field(
        default=None,
        description="Basic cycle length, only used for the run length (num_beats x BCL). It "
        "does not pace anything: set `[activation] period` for that",
    )
    pde: PDEConfig = Field(default_factory=ThetaPDE)
    ode: ODEBackendConfig = Field(default_factory=DolfinODE)
    petsc_options: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _deprecated_theta(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "theta" not in data:
            return data
        data = dict(data)
        theta = data.pop("theta")
        if "splitting" in data:
            raise ValueError("solver: give `splitting`, not the deprecated `theta` as well")
        names = {1.0: "godunov", 0.5: "strang"}
        try:
            if isinstance(theta, bool):  # float(True) == 1.0 would silently pick godunov
                raise TypeError
            data["splitting"] = names[float(theta)]
            data.setdefault("merge_half_steps", False)  # beat <= 0.12: theta = 0.5 was plain Strang
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                "solver.theta is deprecated; only 1.0 (godunov) and 0.5 (strang) are supported; "
                "use solver.splitting",
            ) from None
        logger.warning(
            f"solver.theta is deprecated; use solver.splitting = {data['splitting']!r}",
        )
        return data

    @model_validator(mode="after")
    def _check_end(self) -> "SolverConfig":
        by_time = self.end_time is not None
        by_beats = self.num_beats is not None or self.BCL is not None
        if by_time == by_beats or (by_beats and (self.num_beats is None or self.BCL is None)):
            raise ValueError(
                "solver: give exactly one of `end_time` or (`num_beats` and `BCL`)",
            )
        return self

    @model_validator(mode="after")
    def _check_merge_half_steps(self) -> "SolverConfig":
        if self.merge_half_steps is None:
            # Bypass __setattr__ so the resolved default stays out of model_fields_set.
            self.__dict__["merge_half_steps"] = self.splitting == "strang"
        elif self.merge_half_steps and self.splitting != "strang":
            raise ValueError("solver.merge_half_steps = true needs solver.splitting = 'strang'")
        return self

    def t_end_ms(self) -> float:
        if self.end_time is not None:
            return ms(self.end_time)
        assert self.num_beats is not None and self.BCL is not None
        return self.num_beats * ms(self.BCL)


# --- output / postprocess ---------------------------------------------------------------


class OutputConfig(_Base):
    folder: Path = Path("output")
    save_every: Time = Field(default_factory=lambda: _q("1 ms"))
    fields: list[str] = Field(default_factory=list, description="Extra ODE states to save")
    checkpoint_every: Time = Field(
        default_factory=lambda: _q("0 ms"),
        description="Restart checkpoint interval; 0 = end only",
    )
    performance: bool = False
    log_every: int = Field(default=100, ge=1)


class ECGConfig(_Base):
    electrodes: dict[str, list[float]] | None = Field(
        default=None,
        min_length=1,
        description="Electrode name -> position (2 or 3 numbers), in `unit`. Lead systems "
        "look electrodes up by name (twelve-lead: LA, RA, LL, V1-V6). Give exactly one of "
        "`electrodes` and `file`; with neither, the geometry file's electrodes are used",
    )
    file: Path | None = Field(
        default=None,
        description="A CSV file of electrodes (`name,x,y,z` header, or no header with `names`), "
        "three coordinates each in `unit`, relative to the config",
    )
    names: list[str] | None = Field(
        default=None,
        description="The electrode names of a header-less `file`, one per row",
    )
    unit: str | None = Field(
        default=None,
        description="Length unit of the electrode positions (of `electrodes` or `file`); "
        'default the mesh unit (the file\'s for type = "file", else geometry.unit)',
    )
    conductivity: Literal["monodomain", "identity"] = Field(
        default="monodomain",
        description="The conductivity of the recovery: monodomain = the run's monodomain "
        "tensor (its fibres and conductivities), identity = the unit tensor with C_m = 1 (a "
        "scaled potential)",
    )
    leads: Literal["none", "twelve-lead"] = Field(
        default="none",
        description="Derived lead system written to ecg_leads.csv: none or twelve-lead",
    )
    reference: Literal["potential", "position"] = Field(
        default="potential",
        description="How the leads' reference points are formed: potential = Wilson "
        "terminal from the potentials, position = potentials evaluated at the derived points "
        "(needs leads = twelve-lead)",
    )
    sigma_b: float = Field(default=1.0, description="Bath conductivity")

    @field_validator("unit")
    @classmethod
    def _is_length(cls, v: str | None) -> str | None:
        if v is None:
            return v
        try:
            dim = ureg.Quantity(1, v).dimensionality
        except pint.errors.PintError as e:
            raise ValueError(f"postprocess.ecg.unit must be a valid unit, got {v!r}: {e}") from e
        if dim != ureg.Quantity(1, "m").dimensionality:
            raise ValueError(f"postprocess.ecg.unit must be a length unit, got {v!r}")
        return v

    @field_validator("electrodes")
    @classmethod
    def _positions(cls, v: dict[str, list[float]] | None) -> dict[str, list[float]] | None:
        if v is None:
            return v
        for name, pos in v.items():
            if len(pos) not in (2, 3):
                raise ValueError(
                    f"postprocess.ecg.electrodes.{name} must have 2 or 3 numbers, got {len(pos)}",
                )
        return v

    @model_validator(mode="after")
    def _one_source(self) -> "ECGConfig":
        if self.electrodes is not None and self.file is not None:
            raise ValueError("postprocess.ecg: give either electrodes or file, not both")
        if self.names is not None and self.file is None:
            raise ValueError("postprocess.ecg.names only goes with postprocess.ecg.file")
        return self

    @model_validator(mode="after")
    def _position_needs_leads(self) -> "ECGConfig":
        # Only "position" is refused without leads: config.resolved.toml writes out the
        # default reference = "potential" whatever leads is, and must load back.
        if self.reference == "position" and self.leads == "none":
            raise ValueError(
                "postprocess.ecg.reference = 'position' only applies when leads = 'twelve-lead'",
            )
        return self


class PostprocessConfig(_Base):
    points: dict[str, list[float]] = Field(default_factory=dict)
    activation_threshold: float = 0.0
    ecg: ECGConfig | None = None
    vtx: bool = True
    make_gif: bool = False

    @model_validator(mode="before")
    @classmethod
    def _sigma_b_moved(cls, data: Any) -> Any:
        if isinstance(data, dict) and "sigma_b" in data:
            raise ValueError("postprocess.sigma_b moved to postprocess.ecg.sigma_b")
        return data


class FieldConfig(_Base):
    """A field read from a file, under the name of its `[fields.<name>]` table.

    It takes the place of a field of that name in the geometry file. The file is an
    io4dolfinx function file (a geometry file also is one), and `name` is the field's name
    inside it.
    """

    file: Path = Field(description="The io4dolfinx file holding the field, relative to the config")
    name: str = Field(description="The field's name inside `file`")
    element: str = Field(description='The finite element of the field, e.g. "P_1" or "DG_0"')
    unit: str | None = Field(
        default=None,
        description="The unit of the values. Applied to a field of times (ms without a unit); "
        "otherwise informational (a cell parameter takes the values in its own unit)",
    )
    values: dict[str, float] | None = Field(
        default=None,
        description="A legend of the allowed values, name to number (a categorical field)",
    )
    description: str | None = Field(
        default=None,
        description="What the field is; informational, and not physics",
    )

    @model_validator(mode="after")
    def _says_what_it_is(self) -> "FieldConfig":
        if self.unit is None and self.values is None and self.description is None:
            raise ValueError("a field needs at least one of unit, values and description")
        return self


class Config(_Base):
    geometry: GeometryConfig
    ep: EPConfig = Field(default_factory=EPConfig)
    cell: CellConfig
    activation: ActivationConfig | None = Field(
        default=None,
        description="How the tissue is activated; without it, only by the cell model's own "
        "stimulus",
    )
    solver: SolverConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    fields: dict[str, FieldConfig] = Field(
        default_factory=dict,
        description="Fields by name, read from a file; they win over the geometry file's own",
    )

    @model_validator(mode="before")
    @classmethod
    def _refuse_stimulus(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "stimulus" not in data:
            return data
        if data["stimulus"]:
            raise ValueError(
                '[[stimulus]] was removed: use [activation] (method = "stimulus", amplitude, '
                "duration) with one [[activation.source]] per stimulus; see docs/cli.md",
            )
        # beat <= 0.17 wrote the empty default into config.resolved.toml
        return {k: v for k, v in data.items() if k != "stimulus"}

    @model_validator(mode="after")
    def _check_stimulus_has_a_pde(self) -> "Config":
        if (
            self.solver.pde.type == "none"
            and self.activation is not None
            and self.activation.method == "stimulus"
        ):
            raise ValueError(
                '[solver.pde] type = "none" has no PDE for the current of [activation] '
                'method = "stimulus"; use method = "eikonal" or "prescribed"',
            )
        return self

    @model_validator(mode="after")
    def _check_ode_takes_node_parameters(self) -> "Config":
        ode = self.solver.ode.type
        if ode != "dolfin" and self.activation is not None:
            if self.activation.method == "prescribed":
                raise ValueError(
                    f'[solver.ode] type = "{ode}" takes no parameters per node, which [activation] '
                    'method = "prescribed" sets; use type = "dolfin"',
                )
        return self

    @model_validator(mode="after")
    def _check_ecg_electrodes(self) -> "Config":
        # A "file" or "folder" geometry is a cardiac-geometriesx geometry, which may carry
        # electrodes: whether it does is only known when it is read (`beat post` refuses then).
        ecg = self.postprocess.ecg
        if (
            ecg is not None
            and ecg.electrodes is None
            and ecg.file is None
            and self.geometry.type not in ("file", "folder")
        ):
            raise ValueError(
                "postprocess.ecg has no electrodes: give postprocess.ecg.electrodes or "
                f"postprocess.ecg.file (geometry type {self.geometry.type!r} supplies no "
                "electrodes)",
            )
        return self

    @model_validator(mode="after")
    def _check_c_backend(self) -> "Config":
        ode = self.solver.ode
        if not (isinstance(ode, DolfinODE) and ode.backend == "c"):
            return self
        if self.cell.stiff_states:
            raise ValueError(
                "solver.ode.backend = 'c' does not support cell.stiff_states; "
                "use backend = 'numpy'",
            )
        if not _is_gotranx_scheme(self.cell.scheme):
            raise ValueError(
                f"solver.ode.backend = 'c' needs a gotranx scheme, not "
                f"cell.scheme = {self.cell.scheme!r}",
            )
        return self

    @model_validator(mode="after")
    def _check_times(self) -> "Config":
        if self.output.save_every < self.solver.dt:
            raise ValueError("output.save_every must be >= solver.dt")
        if 0 < ms(self.output.checkpoint_every) < ms(self.solver.dt):
            raise ValueError("output.checkpoint_every must be 0 or >= solver.dt")
        return self


# gotranx schemes that are second order in time (gotranx does not record a scheme's order).
SECOND_ORDER_SCHEMES: frozenset[str] = frozenset(
    {"rush_larsen_2", "generalized_rush_larsen_2", "hybrid_rush_larsen_2"},
)


def _is_gotranx_scheme(name: str) -> bool:
    try:
        import gotranx
    except ImportError:  # cannot tell; `beat run` checks it when it generates the code
        return True
    return name in gotranx.schemes.Scheme.__members__


def cell_scheme_warnings(conf: Config) -> list[str]:
    """Problems with ``cell.scheme`` that validation alone does not catch (empty if none)."""
    cell = conf.cell
    if not _is_gotranx_scheme(cell.scheme):
        return [
            f"cell.scheme = {cell.scheme!r} is not a gotranx scheme; `beat run` will reject it.",
        ]
    uses_scheme = conf.solver.ode.type in ("dolfin", "external_operator")
    if uses_scheme and cell.scheme.startswith("hybrid_") and not cell.stiff_states:
        return [
            f"cell.scheme = {cell.scheme!r} without cell.stiff_states: no state gets the "
            "exponential (Rush-Larsen) update, so every state is stepped explicitly. List the "
            "stiff states in cell.stiff_states.",
        ]
    return []


def config_warnings(conf: Config) -> list[str]:
    """Everything ``beat validate-config`` and ``beat run`` warn about (empty if nothing)."""
    return cell_scheme_warnings(conf) + splitting_order_warnings(conf)


def splitting_order_warnings(conf: Config) -> list[str]:
    """Why a Strang-split run would only be first order in time (empty if it is not).

    Strang splitting is second order only when both sub-steps are: a second-order cell scheme and
    a Crank-Nicolson (theta = 0.5) PDE step. Irksome backends are not checked (their order
    depends on the tableau and its number of stages).
    """
    solver = conf.solver
    if solver.splitting != "strang" or solver.pde.type == "none":  # nothing to split then
        return []
    messages: list[str] = []
    scheme = conf.cell.scheme
    first_order = scheme not in SECOND_ORDER_SCHEMES and _is_gotranx_scheme(scheme)
    if solver.ode.type in ("dolfin", "external_operator") and first_order:
        messages.append(
            f"solver.splitting = 'strang' with cell.scheme = {scheme!r}: the cell scheme is "
            "first order, so the run is only first order in time. Use a second-order scheme "
            "such as 'rush_larsen_2'.",
        )
    if solver.pde.type == "theta" and not math.isclose(solver.pde.theta, 0.5):
        messages.append(
            f"solver.splitting = 'strang' with solver.pde.theta = {solver.pde.theta}: only "
            "theta = 0.5 (Crank-Nicolson) is second order, so the run is only first order in "
            "time.",
        )
    return messages


ALL_MODELS: tuple[type[BaseModel], ...] = tuple(
    obj
    for obj in list(globals().values())
    if isinstance(obj, type) and issubclass(obj, BaseModel) and obj is not BaseModel
)
