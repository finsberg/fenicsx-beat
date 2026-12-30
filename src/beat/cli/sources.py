"""The activation recipe, ``activation.toml``: where and when the excitation starts.

The recipe lists ``[[source]]`` tables and, for ``method = "eikonal"``, an ``[eikonal]`` table.
``[activation]`` in the config (:class:`beat.cli.config.ActivationConfig`) names the file and says
how it activates the tissue. Like ``config.py``, this module must not import dolfinx.
"""

import contextlib
from pathlib import Path
from typing import Annotated, Iterator, Literal, Union

import toml
from pint import Quantity
from pydantic import Field, FiniteFloat, ValidationError, field_validator, model_validator

from .config import (
    ENDO_MARKERS_DEFAULT,
    Config,
    ConfigError,
    Length,
    PositiveVelocity,
    Time,
    _Base,
    _check_current_density,
    _q,
    ms,
)
from .overrides import _format_validation_error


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
        description="Radius around each point, in the mesh unit",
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


class Recipe(_Base):
    """The whole file.

    The mesh unit of the coordinates is the one a `type = "file"` geometry records, else
    `geometry.unit` of the config.
    """

    source: list[Source] = Field(min_length=1, description="The `[[source]]` tables")
    eikonal: EikonalConfig | None = None


#: Sources that stimulate a volume of tissue: they need an amplitude, in uA/cm**3
_VOLUME_SOURCES = ("box", "point", "random_endocardial")
#: Sources that stimulate the membrane: they have a default amplitude
MEMBRANE_SOURCES = ("durrer", "field")


def load_recipe(path: Path) -> Recipe:
    """Read and validate the recipe at ``path``."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Activation recipe {path} does not exist (activation.file)")
    try:
        data = toml.loads(path.read_text())
    except toml.TomlDecodeError as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from e
    try:
        return Recipe.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"{path}: {_format_validation_error(e)}") from e


def check_recipe(conf: Config, recipe: Recipe) -> None:
    """Refuse a ``recipe`` that does not go with ``conf``'s ``[activation]``.

    Whether a marker is on facets or cells, and so the unit of its amplitude, is only known
    from the mesh, and is not checked here.
    """
    activation = conf.activation
    if activation is None:
        return
    if activation.method == "eikonal":
        _check_eikonal(recipe)
    elif activation.method == "stimulus":
        _check_amplitude(activation.amplitude, recipe)


def config_recipe(conf: Config) -> Recipe | None:
    """The recipe ``conf``'s ``[activation]`` names, checked against it; None if its method
    reads none (or there is no ``[activation]``)."""
    activation = conf.activation
    if activation is None or activation.method == "prescribed":
        return None
    assert activation.file is not None  # ActivationConfig requires it
    recipe = load_recipe(activation.file)
    check_recipe(conf, recipe)
    return recipe


def source_name(i: int, source: Source) -> str:
    """How the errors and the log name the recipe's ``i``-th source."""
    return f"source.{i} ({source.type})"


@contextlib.contextmanager
def naming(source: str) -> Iterator[None]:
    """Name ``source`` in the ConfigErrors of the block."""
    try:
        yield
    except ConfigError as e:
        raise ConfigError(f"{source}: {e}") from e


def _named(recipe: Recipe, types: tuple[str, ...]) -> list[str]:
    """The recipe's sources of these types, as they are named in the errors."""
    return [source_name(i, s) for i, s in enumerate(recipe.source) if s.type in types]


def _check_eikonal(recipe: Recipe) -> None:
    fields = _named(recipe, ("field",))
    if fields and len(recipe.source) > 1:
        first = next(i for i, s in enumerate(recipe.source) if s.type == "field")
        other = 1 if first == 0 else 0
        raise ConfigError(
            f"{fields[0]} gives the activation times themselves under activation.method = "
            f'"eikonal", so it must be the only source; remove source.{other} '
            f"({recipe.source[other].type}) or the field",
        )
    if not fields and recipe.eikonal is None:
        raise ConfigError(
            'activation.method = "eikonal" needs an [eikonal] table with the velocities in '
            "the activation recipe",
        )


def _check_amplitude(amplitude: str | None, recipe: Recipe) -> None:
    volume = _named(recipe, _VOLUME_SOURCES)
    membrane = _named(recipe, MEMBRANE_SOURCES)
    if amplitude is None:
        needing = _named(recipe, (*_VOLUME_SOURCES, "marker"))
        if not needing:
            return
        unit = "uA/cm**3" if volume else "uA/cm**2 on facets, uA/cm**3 on cells"
        message = f"activation.amplitude is required by {', '.join(needing)} ({unit})"
        if membrane:
            message += (
                f". It then also replaces the default of {', '.join(membrane)}: one amplitude "
                "serves every source"
            )
        raise ConfigError(message)
    if not volume:
        return
    try:
        _check_current_density(amplitude, (3,))
    except ValueError as e:
        others = _named(recipe, (*MEMBRANE_SOURCES, "marker"))
        shared = f", shared with {', '.join(others)}" if others else ""
        raise ConfigError(f"{', '.join(volume)}{shared}: activation.{e}") from e
