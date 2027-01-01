"""Merge a TOML config with environment variables, ``--set`` overrides and CLI flags.

Precedence (lowest to highest): TOML file < ``BEAT_*`` env vars < ``--set`` < flags.
"""

import functools
import hashlib
import json
import os
import shlex
import typing
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import toml
from pint import Quantity
from pydantic import ValidationError

from .config import ALL_MODELS, ActivationConfig, Config, ConfigError

if TYPE_CHECKING:
    from .sources import Recipe

ENV_PREFIX = "BEAT_"

# Canonical spelling of every config field name, keyed by its lower-case form, so that
# upper-case env vars (BEAT_EP__C_M) and sloppy --set keys map onto e.g. `C_m` / `BCL`.
_KEY_CASE: dict[str, str] = {
    name.lower(): name for model in ALL_MODELS for name in model.model_fields
}


def _is_table_of_names(annotation: Any) -> bool:
    return typing.get_origin(annotation) is dict or any(
        _is_table_of_names(a) for a in typing.get_args(annotation)
    )


# Fields whose keys are names the user or the cell model chose (`parameters`, `regions`,
# `points`, ...). Those keep their case: `cell.parameters.a` is not `activation.foot.A`.
_TABLES_OF_NAMES = {
    name
    for model in ALL_MODELS
    for name, field in model.model_fields.items()
    if _is_table_of_names(field.annotation)
}


def _canonical(keys: Sequence[str]) -> list[str]:
    out: list[str] = []
    for key in keys:
        is_name = bool(out) and out[-1] in _TABLES_OF_NAMES
        out.append(key if is_name else _KEY_CASE.get(key.lower(), key))
    return out


def parse_value(raw: str) -> Any:
    """Parse ``raw`` as a TOML literal, falling back to the plain string."""
    try:
        return toml.loads(f"v = {raw}")["v"]
    except toml.TomlDecodeError:
        return raw


def apply_override(data: dict, dotted: str, value: Any) -> None:
    parts = _canonical(dotted.split("."))
    node: Any = data
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if isinstance(node, list):
            if not part.isdigit() or int(part) >= len(node):
                raise ConfigError(
                    f"{dotted}: list index {part!r} out of range (length {len(node)})",
                )
            if last:
                node[int(part)] = value
            else:
                node = node[int(part)]
            continue
        if not isinstance(node, dict):
            raise ConfigError(
                f"{dotted}: {'.'.join(parts[:i])!r} is not a table, cannot set {part!r}",
            )
        if last:
            node[part] = value
        else:
            node = node.setdefault(part, {})


def env_overrides(environ: Mapping[str, str]) -> list[tuple[str, Any]]:
    """The config overrides in ``environ``: ``BEAT_<SECTION>__<KEY>`` variables only.

    Variables without ``__`` (``BEAT_C_CACHE``, ``BEAT_OPENMP``, ...) configure other parts of
    beat and are skipped; one that starts with a section name and a single ``_``
    (``BEAT_SOLVER_DT``) is probably a typo for ``BEAT_SOLVER__DT`` and warns.
    """
    out = []
    for key, raw in sorted(environ.items()):
        if not key.startswith(ENV_PREFIX) or len(key) == len(ENV_PREFIX):
            continue
        name = key[len(ENV_PREFIX) :]
        if "__" not in name:
            section, _, rest = name.partition("_")
            if section.lower() in Config.model_fields and rest:
                warnings.warn(
                    f"Ignoring {key}: config overrides are {ENV_PREFIX}<SECTION>__<KEY>, "
                    f"did you mean {ENV_PREFIX}{section}__{rest}?",
                    stacklevel=2,
                )
            continue
        dotted = ".".join(_canonical(name.split("__")))
        out.append((dotted, parse_value(raw)))
    return out


def _parse_set(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise ConfigError(f"--set expects KEY=VALUE, got {item!r}")
    key, raw = item.split("=", 1)
    return key.strip(), parse_value(raw.strip())


def _looks_like_value(token: str) -> bool:
    """True if ``token`` is a PETSc option *value*, not the next ``-option`` flag.

    A token that doesn't start with ``-`` is always a value. One that does start with ``-`` is
    normally the next flag (``-ksp_type cg -pc_type hypre``), but PETSc options also take
    negative numbers as values (``-ksp_rtol -1e-6``); those must not be mistaken for a flag.
    """
    if not token.startswith("-"):
        return True
    try:
        float(token)
    except ValueError:
        return False
    return True


def parse_petsc_options(s: str) -> dict[str, str | bool]:
    tokens = shlex.split(s)
    out: dict[str, str | bool] = {}
    i = 0
    while i < len(tokens):
        key = tokens[i].lstrip("-")
        if i + 1 < len(tokens) and _looks_like_value(tokens[i + 1]):
            out[key] = tokens[i + 1]
            i += 2
        else:
            out[key] = True
            i += 1
    return out


def _format_validation_error(err: ValidationError) -> str:
    lines = ["Invalid configuration:"]
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"])
        lines.append(f"  {loc}: {e['msg']}")
    return "\n".join(lines)


def _resolve(base: Path, p: Path) -> Path:
    return p if p.is_absolute() else (base / p).resolve()


def load_config(
    path: Path,
    sets: Sequence[str] = (),
    environ: Mapping[str, str] | None = None,
    output_folder: Path | None = None,
    petsc_options: str | None = None,
    exclude: Sequence[str] = (),
) -> Config:
    """Load, override and validate the config at ``path``.

    ``exclude`` names top-level tables dropped before validation, e.g. ``("postprocess",)``
    to read only the physics of a ``config.resolved.toml`` written by an older beat.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Configuration file {path} does not exist.")
    try:
        data = toml.loads(path.read_text())
    except toml.TomlDecodeError as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from e

    for dotted, value in env_overrides(os.environ if environ is None else environ):
        apply_override(data, dotted, value)
    for item in sets:
        apply_override(data, *_parse_set(item))
    if petsc_options:
        solver = data.setdefault("solver", {})
        solver["petsc_options"] = {
            **solver.get("petsc_options", {}),
            **parse_petsc_options(petsc_options),
        }
    for table in exclude:
        data.pop(table, None)

    try:
        conf = Config.model_validate(data)
    except ValidationError as e:
        raise ConfigError(_format_validation_error(e)) from e

    base = path.parent.resolve()
    conf.cell.ode_file = _resolve(base, conf.cell.ode_file)
    conf.geometry.folder = _resolve(base, conf.geometry.folder)
    if conf.geometry.type == "file":
        conf.geometry.path = _resolve(base, conf.geometry.path)
        if conf.geometry.recipe is not None:
            conf.geometry.recipe = _resolve(base, conf.geometry.recipe)
    for field in conf.fields.values():
        field.file = _resolve(base, field.file)
    if conf.postprocess.ecg is not None and conf.postprocess.ecg.file is not None:
        conf.postprocess.ecg.file = _resolve(base, conf.postprocess.ecg.file)
    if conf.activation is not None and conf.activation.file is not None:
        conf.activation.file = _resolve(base, conf.activation.file)
    conf.output.folder = _resolve(base, conf.output.folder)
    if output_folder is not None:
        conf.output.folder = Path(output_folder).resolve()
    return conf


def _format_quantity(q: Quantity) -> str:
    """Format ``q`` so re-parsing it round-trips the magnitude's type exactly.

    ``str(quantity)`` uses ``"/"`` for units with a negative exponent (e.g. ``"1400 /
    centimeter"``), and pint's parser evaluates that as a division, silently promoting an
    integer magnitude to a float. Spelling every unit with an explicit ``**`` exponent instead
    (``"1400 centimeter**-1"``) avoids the division and round-trips losslessly, which matters
    because ``physics_hash`` must not change just because a config was dumped and reloaded.
    """
    magnitude, unit_exponents = q.to_tuple()
    parts = [f"{name}**{exp}" if exp != 1 else name for name, exp in unit_exponents]
    return f"{magnitude} {' * '.join(parts)}".strip()


def _toml_safe(value: Any) -> Any:
    if isinstance(value, Quantity):
        return _format_quantity(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _toml_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_toml_safe(v) for v in value]
    return value


def dump_config(conf: Config, path: Path) -> None:
    # mode="python" hands back raw pint.Quantity objects so we can format them ourselves
    # (see _format_quantity); pydantic-pint's core schema declares a str return type for this
    # field regardless of mode, so pydantic warns about the "unexpected" Quantity value even
    # though returning it is exactly what mode="python" is documented to do. Harmless; silenced
    # so it doesn't drown out real warnings.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
        dumped = conf.model_dump(mode="python", exclude_none=True)
    _drop_unset(dumped, "", "fields")  # no empty [fields] table
    if "activation" in dumped:
        _drop_unset(dumped, "activation", "source")
    data = _toml_safe(dumped)
    Path(path).write_text(toml.dumps(data))


def file_hash(path: Path) -> str:
    path = Path(path)
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError as e:
        raise ConfigError(f"{path}: file not found") from e


def _file_unit(path: Path) -> str | None:
    """The unit the geometry file ``path`` records, read on this rank alone: ``None`` if it
    records none (format 0), is missing or cannot be read as a geometry file (which reading
    the mesh then reports)."""
    from mpi4py import MPI

    from cardiac_geometries.geometry import infer_io_backend
    from cardiac_geometries.metadata import read_metadata

    if not Path(path).is_file():
        return None
    try:
        metadata = read_metadata(Path(path), MPI.COMM_SELF, infer_io_backend(Path(path)))
    except Exception:  # noqa: BLE001 - not a geometry file: no unit recorded
        return None
    return (metadata or {}).get("unit")


def _file_geometry_physics(geometry: Any, dumped: dict[str, Any]) -> dict[str, Any]:
    """The `[geometry]` entries of a `type = "file"` that are physics.

    The paths are not: with a recipe the file is what the recipe, and the files it reads, make
    (cardiac-geometriesx records both in the built file, and `resolve` gives them without
    building it), without one it is the file's contents. Nor is `unit` when the file records
    one, which is then used instead; when it records none (or is not built yet), `unit` is the
    mesh's unit, and so physics. Not collective (the recipe and the file's metadata are read on
    this rank, on `COMM_SELF`), so it can be taken on rank 0 alone.
    """
    for key in ("path", "recipe", "folder"):
        dumped.pop(key, None)
    if dumped.get("unit") is None or _file_unit(geometry.path) is not None:
        dumped.pop("unit", None)
    if geometry.recipe is None:
        dumped["file"] = file_hash(geometry.path)
        return dumped
    from mpi4py import MPI

    from cardiac_geometries import recipe

    try:
        resolved = recipe.resolve(geometry.recipe, MPI.COMM_SELF)
    except (ValueError, FileNotFoundError) as e:
        raise ConfigError(f"geometry.recipe {geometry.recipe}: {e}") from e
    dumped["recipe"] = resolved.recipe
    dumped["inputs"] = resolved.inputs
    return dumped


def _drop_unset(data: dict[str, Any], section: str, *keys: str) -> None:
    """Remove the ``keys`` of the (dotted, ``"solver.pde"``; ``""`` for the top level)
    ``section`` of ``data`` that are empty or false, so that a config key added later hashes as
    before while a config leaves it unset."""
    target = functools.reduce(lambda d, k: d[k], section.split("."), data) if section else data
    for key in keys:
        if not target.get(key):
            target.pop(key, None)


#: The `[activation]` keys each method reads, besides the recipe
_ACTIVATION_KEYS: dict[str, tuple[str, ...]] = {
    "stimulus": ("amplitude", "duration"),
    "eikonal": ("foot",),
    "prescribed": ("times", "start_parameter", "period_parameter"),
}


def _activation_physics(
    activation: ActivationConfig,
    dumped: dict[str, Any],
    recipe: "Recipe | None",
) -> dict[str, Any]:
    """The `[activation]` entries that are physics: the keys its method reads and what the
    recipe says, wherever it is written. Its `[eikonal]` only if there is something to solve: not
    under another method, nor for a `field` source, which gives the times itself."""
    from .sources import read_recipe  # it imports this module

    keys = ("method", "start", "period", *_ACTIVATION_KEYS[activation.method])
    physics = {key: dumped[key] for key in keys}
    if activation.method != "prescribed":
        recipe = recipe or read_recipe(activation)
        solved = activation.method == "eikonal" and [s.type for s in recipe.source] != ["field"]
        exclude = None if solved else {"eikonal"}
        physics["recipe"] = recipe.model_dump(mode="json", exclude=exclude)
    return physics


def physics_hash(conf: Config, recipe: "Recipe | None" = None) -> str:
    """Hash of everything that must not change across a restart.

    Excludes run length (solver.end_time/num_beats/BCL -- BCL only sets the run length, it
    paces nothing), output and postprocess settings, and
    replaces cell.ode_file's path by its contents' hash (so a moved run can still restart).
    geometry.folder is kept only for geometry.type == "folder", where it *is* the mesh being
    simulated; for every other (generated) geometry type it's just a cache location, so it's
    dropped like any other non-physics path.
    The sources hash the same in the config as in activation.file, whose path is no physics (see
    _activation_physics): ``recipe``, if the caller has loaded it, else what they are now.
    """
    data = conf.model_dump(
        mode="json",
        exclude={"output": True, "postprocess": True, "solver": {"end_time", "num_beats", "BCL"}},
    )
    data["cell"]["ode_file"] = file_hash(conf.cell.ode_file)
    if conf.activation is None:
        del data["activation"]
        data["stimulus"] = []  # as beat <= 0.17 without a [[stimulus]]
    else:
        data["activation"] = _activation_physics(conf.activation, data["activation"], recipe)
    # beat <= 0.12 stored the splitting as solver.theta; hash it the old way so a checkpoint
    # written before solver.splitting existed still restarts.
    data["solver"]["theta"] = {"godunov": 1.0, "strang": 0.5}[data["solver"].pop("splitting")]
    # Keys added later, hashed the old way while unset (empty or false):
    _drop_unset(data, "cell", "stiff_states")  # not in beat <= 0.12
    _drop_unset(data, "solver", "merge_half_steps")  # not in beat <= 0.13
    _drop_unset(data, "solver.pde", "lump_mass")  # not in beat <= 0.15
    if data["cell"]["layers"] is None:
        # One region hashes as beat <= 0.17's default `[cell.layers] method = "none"` did
        data["cell"]["layers"] = {"method": "none"}
    # How the cell model is stepped is not physics (the result agrees to round-off)
    for key in ("backend", "threads"):
        data["solver"]["ode"].pop(key, None)
    if data["geometry"].get("type") != "folder":
        data["geometry"].pop("folder", None)
    if conf.geometry.type == "file":
        data["geometry"] = _file_geometry_physics(conf.geometry, data["geometry"])
    _drop_unset(data, "", "fields")  # not in beat <= 0.17
    _drop_unset(data, "ep.conductivity", "calibrate")  # not in beat <= 0.17
    # Orthotropic conductivities, not in beat <= 0.17.1
    _drop_unset(data, "ep.conductivity", "sigma_in", "sigma_en")
    if data["ep"]["conductivity"].get("calibrate"):
        _drop_unset(data, "ep.conductivity.calibrate", "normal")
    fibers = data.get("geometry", {}).get("fibers")
    if isinstance(fibers, dict) and not fibers.get("sheet"):
        fibers.pop("sheet", None)
    for field in data.get("fields", {}).values():
        field["file"] = file_hash(field["file"])  # the contents, not the path
        field.pop("description", None)  # informational, not physics
    blob = json.dumps(data, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


# Defaults that a later beat changed, keyed by the last release that had them: a run started
# with them (config not setting these keys) no longer matches a default-relying config's
# physics_hash. A section may be dotted ("solver.pde"). Each release lists every default that
# changed since it, so a run of that release is matched by setting them all.
LEGACY_DEFAULTS: dict[str, dict[tuple[str, str], str | bool]] = {
    "0.16": {
        ("solver.pde", "linear_solver"): "direct",
    },
    "0.13": {
        ("cell", "scheme"): "generalized_rush_larsen",
        ("solver", "splitting"): "godunov",
        ("solver", "merge_half_steps"): False,  # beat <= 0.13 never merged half-steps
        ("solver.pde", "linear_solver"): "direct",
    },
}


def _section(conf: Any, section: str) -> Any:
    """The (possibly dotted, "solver.pde") section of ``conf``."""
    return functools.reduce(getattr, section.split("."), conf)


def _copy_with(model: Any, path: list[str], update: dict[str, Any]) -> Any:
    """A copy of ``model`` with ``update`` applied to the section at ``path``, copied down it."""
    if not path:
        return model.model_copy(update=update)
    head, *rest = path
    return model.model_copy(update={head: _copy_with(getattr(model, head), rest, update)})


def legacy_defaults_hint(conf: Config, recorded_hash: str) -> str:
    """Explain a physics-hash mismatch caused only by a later beat's defaults ("" otherwise).

    Tries the releases of :data:`LEGACY_DEFAULTS` newest first and names the first whose
    defaults, put in place of the keys ``conf`` leaves unset, give ``recorded_hash``.
    """
    for release, defaults in LEGACY_DEFAULTS.items():
        hint = _release_hint(conf, recorded_hash, release, defaults)
        if hint:
            return hint
    return ""


def _release_hint(
    conf: Config,
    recorded_hash: str,
    release: str,
    defaults: dict[tuple[str, str], str | bool],
) -> str:
    unset = [
        (section, key)
        for section, key in defaults
        if key not in _section(conf, section).model_fields_set
        # [solver.pde] type = "none" has no linear_solver to add
        and key in type(_section(conf, section)).model_fields
    ]
    if not unset:
        return ""
    updates: dict[str, dict] = {}
    for section, key in unset:
        updates.setdefault(section, {})[key] = defaults[section, key]
    old = conf
    for section, update in updates.items():
        old = _copy_with(old, section.split("."), update)
    if physics_hash(old) != recorded_hash:
        return ""
    # merge_half_steps is only worth naming when it differs from what an unset key resolves to
    # for the (legacy) splitting, i.e. for Strang; Godunov already resolves it to false.
    named = [
        (s, k)
        for s, k in unset
        if (s, k) != ("solver", "merge_half_steps") or old.solver.splitting == "strang"
    ]

    def literal(value: str | bool) -> str:
        return json.dumps(value)  # TOML literal: "text" / false

    by_section: dict[str, list[str]] = {}
    for s, k in named:
        by_section.setdefault(s, []).append(f"{k} = {literal(defaults[s, k])}")
    lines = " and ".join(f"{' and '.join(items)} under [{s}]" for s, items in by_section.items())
    sets = " ".join(f"--set {s}.{k}={literal(defaults[s, k])}" for s, k in named)
    return (
        f" This run was started with the defaults of beat <= {release}; to continue it, add "
        f"{lines} to the config (or pass {sets})."
    )
