"""The activation recipe: where and when the excitation starts.

It is written in the config (``[[activation.source]]``, ``[activation.eikonal]``), or in a file of
its own that ``activation.file`` names (``[[source]]``, ``[eikonal]``), for configs that share it.
The models of the sources are in :mod:`beat.cli.config`. Like ``config.py``, this module must not
import dolfinx.
"""

import contextlib
from pathlib import Path
from typing import Iterator

import toml
from pydantic import Field, ValidationError

from .config import (
    ActivationConfig,
    Config,
    ConfigError,
    EikonalConfig,
    Source,
    _Base,
    _check_current_density,
)
from .overrides import _format_validation_error


class Recipe(_Base):
    """The whole file that `activation.file` names: the tables of `[activation]` above.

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


def read_recipe(activation: ActivationConfig) -> Recipe:
    """The sources and velocities of ``activation``: its own, or those of ``activation.file``.
    Not for ``method = "prescribed"``, which has none."""
    if activation.file is not None:
        return load_recipe(activation.file)
    return Recipe(source=activation.source, eikonal=activation.eikonal)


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
    """The recipe of ``conf``'s ``[activation]``, checked against it; None if its method reads
    none (or there is no ``[activation]``)."""
    activation = conf.activation
    if activation is None or activation.method == "prescribed":
        return None
    recipe = read_recipe(activation)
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
            'activation.method = "eikonal" needs the velocities: an [activation.eikonal] table '
            "(or [eikonal] in the file that activation.file names)",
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
