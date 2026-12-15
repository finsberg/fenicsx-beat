# CLI configuration reference

Generated from `beat.cli.config` by `scripts/gen_cli_reference.py` -- do not edit.
Quantities are strings with units, e.g. `"0.05 ms"`.

## `[geometry]`

### FolderGeometry (`folder`)

| Field | Type | Default | Description |
|---|---|---|---|
| `unit` | str | `'mm'` | Length unit of the mesh coordinates |
| `folder` | path | `'geometry'` | type=folder: folder to read. Generated types (slab, lv_ellipsoid, biv_ellipsoid, ukb): cache root, each mesh is cached in its own <hash>/ subfolder |
| `type` | 'folder' | `'folder'` |  |
| `fibers` | FromGeometryFibers \| AxisFibers \| IsotropicFibers | `FromGeometryFibers(type='from_geometry')` |  |

### FileGeometry (`file`)

A cardiac-geometriesx geometry file, optionally built from a recipe.

With a `recipe` the file is built (or rebuilt, when the recipe or a file it reads changed)
by `beat geometry` and `beat run`, and `beat run --no-prepare` refuses a stale one. The
file's own length unit is the truth: `unit` need not be given, and a `unit` that differs
from the file's is warned about and ignored.

| Field | Type | Default | Description |
|---|---|---|---|
| `unit` | str (optional) | – | Length unit of the mesh coordinates. Unset: the file's own, which is used in any case (a different value here only gives a warning) |
| `type` | 'file' | `'file'` |  |
| `path` | path | **required** | The geometry file (.h5), relative to the config's folder |
| `recipe` | path (optional) | – | A cardiac-geometriesx recipe (TOML), relative to the config's folder. The file at `path` is built from it by `beat geometry` when missing or out of date |
| `fibers` | FromGeometryFibers \| AxisFibers \| IsotropicFibers | `FromGeometryFibers(type='from_geometry')` |  |

### IntervalGeometry (`interval`)

| Field | Type | Default | Description |
|---|---|---|---|
| `unit` | str | `'mm'` | Length unit of the mesh coordinates |
| `folder` | path | `'geometry'` | type=folder: folder to read. Generated types (slab, lv_ellipsoid, biv_ellipsoid, ukb): cache root, each mesh is cached in its own <hash>/ subfolder |
| `type` | 'interval' | `'interval'` |  |
| `length` | float | `10.0` | Cable length (geometry.unit) |
| `dx` | float | `0.1` | Element size (geometry.unit) |
| `fibers` | FromGeometryFibers \| AxisFibers \| IsotropicFibers | `IsotropicFibers(type='isotropic')` |  |

### RectangleGeometry (`rectangle`)

| Field | Type | Default | Description |
|---|---|---|---|
| `unit` | str | `'mm'` | Length unit of the mesh coordinates |
| `folder` | path | `'geometry'` | type=folder: folder to read. Generated types (slab, lv_ellipsoid, biv_ellipsoid, ukb): cache root, each mesh is cached in its own <hash>/ subfolder |
| `type` | 'rectangle' | `'rectangle'` |  |
| `lx` | float | `1.0` |  |
| `ly` | float | `1.0` |  |
| `dx` | float | `0.05` |  |
| `fibers` | FromGeometryFibers \| AxisFibers \| IsotropicFibers | `IsotropicFibers(type='isotropic')` |  |

### BoxSlabGeometry (`box_slab`)

Structured tetrahedral box (beat.geometry.get_3D_slab_mesh); no gmsh needed.

| Field | Type | Default | Description |
|---|---|---|---|
| `unit` | str | `'mm'` | Length unit of the mesh coordinates |
| `folder` | path | `'geometry'` | type=folder: folder to read. Generated types (slab, lv_ellipsoid, biv_ellipsoid, ukb): cache root, each mesh is cached in its own <hash>/ subfolder |
| `type` | 'box_slab' | `'box_slab'` |  |
| `lx` | float | `20.0` |  |
| `ly` | float | `7.0` |  |
| `lz` | float | `3.0` |  |
| `dx` | float | `0.5` |  |
| `fibers` | FromGeometryFibers \| AxisFibers \| IsotropicFibers | `AxisFibers(type='axis', direction='x', sheet=None)` |  |

### SlabGeometry (`slab`)

| Field | Type | Default | Description |
|---|---|---|---|
| `unit` | str | `'mm'` | Length unit of the mesh coordinates |
| `folder` | path | `'geometry'` | type=folder: folder to read. Generated types (slab, lv_ellipsoid, biv_ellipsoid, ukb): cache root, each mesh is cached in its own <hash>/ subfolder |
| `fiber_angle_endo` | float | `60.0` |  |
| `fiber_angle_epi` | float | `-60.0` |  |
| `fiber_space` | str | `'P_1'` |  |
| `fibers` | FromGeometryFibers \| AxisFibers \| IsotropicFibers | `FromGeometryFibers(type='from_geometry')` |  |
| `type` | 'slab' | `'slab'` |  |
| `lx` | float | `20.0` |  |
| `ly` | float | `7.0` |  |
| `lz` | float | `3.0` |  |
| `dx` | float | `1.0` |  |

### LVEllipsoidGeometry (`lv_ellipsoid`)

| Field | Type | Default | Description |
|---|---|---|---|
| `unit` | str | `'mm'` | Length unit of the mesh coordinates |
| `folder` | path | `'geometry'` | type=folder: folder to read. Generated types (slab, lv_ellipsoid, biv_ellipsoid, ukb): cache root, each mesh is cached in its own <hash>/ subfolder |
| `fiber_angle_endo` | float | `60.0` |  |
| `fiber_angle_epi` | float | `-60.0` |  |
| `fiber_space` | str | `'P_1'` |  |
| `fibers` | FromGeometryFibers \| AxisFibers \| IsotropicFibers | `FromGeometryFibers(type='from_geometry')` |  |
| `type` | 'lv_ellipsoid' | `'lv_ellipsoid'` |  |
| `r_short_endo` | float | `7.0` |  |
| `r_short_epi` | float | `10.0` |  |
| `r_long_endo` | float | `17.0` |  |
| `r_long_epi` | float | `20.0` |  |
| `psize_ref` | float | `3.0` |  |
| `mu_apex_endo` | float | `-3.141592653589793` |  |
| `mu_base_endo` | float | `-1.2722641256100204` |  |
| `mu_apex_epi` | float | `-3.141592653589793` |  |
| `mu_base_epi` | float | `-1.318116071652818` |  |

### BiVEllipsoidGeometry (`biv_ellipsoid`)

| Field | Type | Default | Description |
|---|---|---|---|
| `unit` | str | `'mm'` | Length unit of the mesh coordinates |
| `folder` | path | `'geometry'` | type=folder: folder to read. Generated types (slab, lv_ellipsoid, biv_ellipsoid, ukb): cache root, each mesh is cached in its own <hash>/ subfolder |
| `fiber_angle_endo` | float | `60.0` |  |
| `fiber_angle_epi` | float | `-60.0` |  |
| `fiber_space` | str | `'P_1'` |  |
| `fibers` | FromGeometryFibers \| AxisFibers \| IsotropicFibers | `FromGeometryFibers(type='from_geometry')` |  |
| `type` | 'biv_ellipsoid' | `'biv_ellipsoid'` |  |
| `char_length` | float | `0.5` |  |

### UKBGeometry (`ukb`)

| Field | Type | Default | Description |
|---|---|---|---|
| `unit` | str | `'mm'` | Length unit of the mesh coordinates |
| `folder` | path | `'geometry'` | type=folder: folder to read. Generated types (slab, lv_ellipsoid, biv_ellipsoid, ukb): cache root, each mesh is cached in its own <hash>/ subfolder |
| `fiber_angle_endo` | float | `60.0` |  |
| `fiber_angle_epi` | float | `-60.0` |  |
| `fiber_space` | str | `'P_1'` |  |
| `fibers` | FromGeometryFibers \| AxisFibers \| IsotropicFibers | `FromGeometryFibers(type='from_geometry')` |  |
| `type` | 'ukb' | `'ukb'` |  |
| `mode` | int | `-1` |  |
| `std` | float | `1.5` |  |
| `case` | 'ED' \| 'ES' | `'ED'` |  |
| `char_length_max` | float | `5.0` |  |
| `char_length_min` | float | `5.0` |  |
| `clipped` | bool | `False` |  |

## `[geometry.fibers]`

### FromGeometryFibers (`from_geometry`)

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | 'from_geometry' | `'from_geometry'` |  |

### AxisFibers (`axis`)

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | 'axis' | `'axis'` |  |
| `direction` | 'x' \| 'y' \| 'z' | `'x'` |  |
| `sheet` | 'x' \| 'y' \| 'z' (optional) | – | Sheet direction, for orthotropic conductivities (ep.conductivity sigma_in/sigma_en or calibrate.normal); the sheet normal is fibers x sheet |

### IsotropicFibers (`isotropic`)

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | 'isotropic' | `'isotropic'` |  |

## `[ep]`

### EPConfig

| Field | Type | Default | Description |
|---|---|---|---|
| `chi` | Quantity | `'1400 cm**-1'` | Surface to volume ratio |
| `C_m` | Quantity | `'1 uF/cm**2'` | Membrane capacitance |
| `conductivity` | ConductivityConfig | `ConductivityConfig(preset=None, sigma_il=None, sigma_it=None, sigma_el=None, sigma_et=None, sigma_in=None, sigma_en=None, calibrate=None)` |  |

### ConductivityConfig

| Field | Type | Default | Description |
|---|---|---|---|
| `preset` | 'Niederer' \| 'Bishop' (optional) | – | Literature set from beat.conductivities.default_conductivities; explicit sigma_* override it field by field |
| `sigma_il` | Quantity (optional) | – |  |
| `sigma_it` | Quantity (optional) | – |  |
| `sigma_el` | Quantity (optional) | – |  |
| `sigma_et` | Quantity (optional) | – |  |
| `sigma_in` | Quantity (optional) | – | Intracellular conductivity along the sheet normal: with sigma_en, the conductivities are orthotropic and sigma_it/sigma_et act along the sheets |
| `sigma_en` | Quantity (optional) | – | Extracellular conductivity along the sheet normal (with sigma_in) |
| `calibrate` | CalibrateConfig (optional) | – | Tune the conductivities to target velocities instead (excludes preset and sigma_*) |

### CalibrateConfig

Conductivities tuned so that plane waves along and across the fibres travel at the
target velocities on a slab with the mesh's resolution (cubes as large as those of a
structured mesh of the same mean edge length), with
beat.conduction_velocity.calibrate_conductivities. The result is cached in
`<output.folder>/calibration/`, keyed by everything it depends on.

| Field | Type | Default | Description |
|---|---|---|---|
| `longitudinal` | Quantity | **required** | Target conduction velocity along the fibres (a bare number is mm/ms) |
| `transverse` | Quantity | **required** | Target conduction velocity across the fibres, along the sheets if normal is given (a bare number is mm/ms) |
| `normal` | Quantity (optional) | – | Target conduction velocity along the sheet normal (a bare number is mm/ms): the conductivities become orthotropic. Without it the velocity across the fibres is the same in every direction |
| `start` | 'Niederer' \| 'Bishop' | `'Niederer'` | Literature set the calibration starts from and scales |
| `rtol` | float | `0.02` | Relative tolerance on the velocities |

## `[cell]`

### CellConfig

| Field | Type | Default | Description |
|---|---|---|---|
| `ode_file` | path | **required** | Path to the gotranx .ode cell model |
| `scheme` | str | `'rush_larsen_2'` | gotranx scheme that steps the cell model (default rush_larsen_2, second order) |
| `stiff_states` | list[str] | `[]` | States given the exponential (Rush-Larsen) update; only for the hybrid_* schemes |
| `v_name` | str | `'v'` | Name of the transmembrane potential state |
| `parameters` | dict[str, float] | `{}` | Parameter overrides for every region; `[cell.regions.<name>]` overrides them per region |
| `steady_state` | SteadyStateConfig (optional) | – | If set, pre-pace a single cell of each region to steady state before the tissue run |
| `layers` | FieldLayers \| RuleLayers \| CellTagLayers (optional) | – | Where each node's region comes from: a categorical field, a rule or the cell tags. Without it the tissue is one region, `tissue` |
| `regions` | dict[str, RegionConfig] | `{}` | Parameter overrides per region, by the region's name |

### SteadyStateConfig

| Field | Type | Default | Description |
|---|---|---|---|
| `num_beats` | int | `20` |  |
| `BCL` | Quantity | `'1000 ms'` |  |
| `dt` | Quantity | `'0.05 ms'` |  |
| `track` | list[str] | `[]` | States to record |

### RegionConfig

| Field | Type | Default | Description |
|---|---|---|---|
| `parameters` | dict[str, float] | `{}` |  |

## `[cell.layers]`

### FieldLayers (`field`)

Each node's region from a categorical field: the regions are the names of its legend.

| Field | Type | Default | Description |
|---|---|---|---|
| `source` | 'field' | `'field'` |  |
| `field` | str | **required** | Name of a categorical scalar P1 field (a `[fields.<name>]` table or the geometry's); its legend (`values`) names the regions |

### RuleLayers (`rule`)

Each node's region computed by a rule: `transmural` gives `endo`, `mid` and `epi`.

| Field | Type | Default | Description |
|---|---|---|---|
| `source` | 'rule' | `'rule'` |  |
| `rule` | 'transmural' | `'transmural'` |  |
| `endo_size` | float | `0.3` |  |
| `epi_size` | float | `0.3` |  |
| `endo_markers` | list[str] (optional) | – | Facet markers of the endocardium. Default: ["ENDO"] if present, else ["LV_ENDO", "RV_ENDO"] (UKB) if present, else ["LV", "RV"] (BiV ellipsoid) |
| `epi_marker` | str | `'EPI'` |  |

### CellTagLayers (`cell_tags`)

Each node's region from the geometry's cell tags, the regions named after their markers.

| Field | Type | Default | Description |
|---|---|---|---|
| `source` | 'cell_tags' | `'cell_tags'` |  |

## `[[stimulus]]`

### MarkerStimulus (`marker`)

| Field | Type | Default | Description |
|---|---|---|---|
| `amplitude` | str | **required** | Current density: uA/cm**2 for a marker stimulus on a facet marker, uA/cm**3 for a marker stimulus on a cell marker and for box/random_endocardial stimuli (any mesh dimension); see beat.stimulation.define_stimulus |
| `duration` | Quantity | `'2 ms'` |  |
| `start` | Quantity | `'0 ms'` |  |
| `period` | Quantity (optional) | – | If set, repeat the pulse every period |
| `num_pulses` | int (optional) | – | Number of pulses (requires period). Default: until the end time |
| `type` | 'marker' | `'marker'` |  |
| `marker` | str | **required** | Facet or cell marker name from the geometry |

### BoxStimulus (`box`)

| Field | Type | Default | Description |
|---|---|---|---|
| `amplitude` | str | **required** | Current density: uA/cm**2 for a marker stimulus on a facet marker, uA/cm**3 for a marker stimulus on a cell marker and for box/random_endocardial stimuli (any mesh dimension); see beat.stimulation.define_stimulus |
| `duration` | Quantity | `'2 ms'` |  |
| `start` | Quantity | `'0 ms'` |  |
| `period` | Quantity (optional) | – | If set, repeat the pulse every period |
| `num_pulses` | int (optional) | – | Number of pulses (requires period). Default: until the end time |
| `type` | 'box' | `'box'` |  |
| `min` | list[float] | **required** |  |
| `max` | list[float] | **required** |  |

### RandomEndocardialStimulus (`random_endocardial`)

| Field | Type | Default | Description |
|---|---|---|---|
| `amplitude` | str | **required** | Current density: uA/cm**2 for a marker stimulus on a facet marker, uA/cm**3 for a marker stimulus on a cell marker and for box/random_endocardial stimuli (any mesh dimension); see beat.stimulation.define_stimulus |
| `duration` | Quantity | `'2 ms'` |  |
| `start` | Quantity | `'0 ms'` |  |
| `period` | Quantity (optional) | – | If set, repeat the pulse every period |
| `num_pulses` | int (optional) | – | Number of pulses (requires period). Default: until the end time |
| `type` | 'random_endocardial' | `'random_endocardial'` |  |
| `markers` | list[str] (optional) | – | Facet markers of the endocardium. Default: ["ENDO"] if present, else ["LV_ENDO", "RV_ENDO"] (UKB) if present, else ["LV", "RV"] (BiV ellipsoid) |
| `num_points` | int | `200` |  |
| `delay_range` | tuple[Quantity, Quantity] | `('0 ms', '4 ms')` |  |
| `seed` | int | `0` |  |
| `tol` | float | `1.0` | Radius around each point (the mesh unit: the file's for type = "file", else geometry.unit) |

## `[solver]`

### SolverConfig

| Field | Type | Default | Description |
|---|---|---|---|
| `dt` | Quantity | `'0.05 ms'` |  |
| `splitting` | 'godunov' \| 'strang' | `'strang'` | Operator splitting: 'godunov' (first order) or 'strang' (second order with a second-order cell.scheme and solver.pde.theta = 0.5) |
| `merge_half_steps` | bool (optional) | – | Merge consecutive Strang ODE half-steps: still second order at Godunov's cost per step, with a larger error than plain Strang at the same dt. The state is synchronized at every save and checkpoint. Default: true for splitting = 'strang', false for 'godunov' |
| `end_time` | Quantity (optional) | – | Simulated end time. Give either this or num_beats and BCL |
| `num_beats` | int (optional) | – | Run length in beats: end time = num_beats x BCL |
| `BCL` | Quantity (optional) | – | Basic cycle length, only used for the run length (num_beats x BCL). It does not pace anything: set a [[stimulus]] period for that |
| `pde` | ThetaPDE \| IrksomePDE | `ThetaPDE(type='theta', theta=0.5, linear_solver='iterative', lump_mass=False)` |  |
| `ode` | DolfinODE \| IrksomeODE \| ExternalOperatorODE | `DolfinODE(type='dolfin', backend='numpy', threads=1)` |  |
| `petsc_options` | dict[str, str \| int \| float \| bool] | `{}` |  |

## `[solver.pde]`

### ThetaPDE (`theta`)

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | 'theta' | `'theta'` |  |
| `theta` | float | `0.5` | PDE theta-scheme parameter |
| `linear_solver` | 'direct' \| 'iterative' | `'iterative'` | 'iterative' (the default since beat 0.17): conjugate gradients with an algebraic multigrid (BoomerAMG) preconditioner, warm-started from the previous step. 'direct': an LU factorization (MUMPS), the default of beat <= 0.16 |
| `lump_mass` | bool | `False` | Lump the mass matrix (row sums on the diagonal), as openCARP and CARPentry do by default, e.g. to compare with them like for like. Applies to the mass term only. The default, the consistent mass matrix, is more accurate on coarse meshes: with lumping, activation is later there (Niederer et al. 2011, doi:10.1098/rsta.2011.0139, Sec. 6) |

### IrksomePDE (`irksome`)

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | 'irksome' | `'irksome'` |  |
| `tableau` | str | `'RadauIIA'` | Irksome Butcher tableau class name |
| `stages` | int | `1` |  |
| `linear_solver` | 'direct' \| 'iterative' | `'direct'` |  |
| `lump_mass` | bool | `False` | Not supported by the irksome PDE: only false is accepted. Use type = 'theta' to lump the mass matrix |

## `[solver.ode]`

### DolfinODE (`dolfin`)

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | 'dolfin' | `'dolfin'` |  |
| `backend` | 'numpy' \| 'c' | `'numpy'` | How the cell model is stepped: 'numpy' (the generated Python module) or 'c' (beat's compiled C step, needs a C compiler; not physics: the result agrees to round-off) |
| `threads` | int | `1` | OpenMP threads of the C step (needs backend = 'c' and OpenMP); the result does not depend on the thread count |

### IrksomeODE (`irksome`)

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | 'irksome' | `'irksome'` |  |
| `tableau` | str | `'RadauIIA'` |  |
| `stages` | int | `1` |  |

### ExternalOperatorODE (`external_operator`)

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | 'external_operator' | `'external_operator'` |  |

## `[output]`

### OutputConfig

| Field | Type | Default | Description |
|---|---|---|---|
| `folder` | path | `'output'` |  |
| `save_every` | Quantity | `'1 ms'` |  |
| `fields` | list[str] | `[]` | Extra ODE states to save |
| `checkpoint_every` | Quantity | `'0 ms'` | Restart checkpoint interval; 0 = end only |
| `performance` | bool | `False` |  |
| `log_every` | int | `100` |  |

## `[fields.<name>]`

### FieldConfig

A field read from a file, under the name of its `[fields.<name>]` table.

It takes the place of a field of that name in the geometry file. The file is an
io4dolfinx function file (a geometry file also is one), and `name` is the field's name
inside it.

| Field | Type | Default | Description |
|---|---|---|---|
| `file` | path | **required** | The io4dolfinx file holding the field, relative to the config |
| `name` | str | **required** | The field's name inside `file` |
| `element` | str | **required** | The finite element of the field, e.g. "P_1" or "DG_0" |
| `unit` | str (optional) | – | The unit of the values; informational, not applied (a cell parameter takes the values in its own unit) |
| `values` | dict[str, float] (optional) | – | A legend of the allowed values, name to number (a categorical field) |
| `description` | str (optional) | – | What the field is; informational, and not physics |

## `[postprocess]`

### PostprocessConfig

| Field | Type | Default | Description |
|---|---|---|---|
| `points` | dict[str, list[float]] | `{}` |  |
| `activation_threshold` | float | `0.0` |  |
| `ecg` | ECGConfig (optional) | – |  |
| `vtx` | bool | `True` |  |
| `make_gif` | bool | `False` |  |

## `[postprocess.ecg]`

### ECGConfig

| Field | Type | Default | Description |
|---|---|---|---|
| `electrodes` | dict[str, list[float]] (optional) | – | Electrode name -> position (2 or 3 numbers), in `unit`. Lead systems look electrodes up by name (twelve-lead: LA, RA, LL, V1-V6). Give exactly one of `electrodes` and `file`; with neither, the geometry file's electrodes are used |
| `file` | path (optional) | – | A CSV file of electrodes (`name,x,y,z` header, or no header with `names`), three coordinates each in `unit`, relative to the config |
| `names` | list[str] (optional) | – | The electrode names of a header-less `file`, one per row |
| `unit` | str (optional) | – | Length unit of the electrode positions (of `electrodes` or `file`); default the mesh unit (the file's for type = "file", else geometry.unit) |
| `conductivity` | 'monodomain' \| 'identity' | `'monodomain'` | The conductivity of the recovery: monodomain = the run's monodomain tensor (its fibres and conductivities), identity = the unit tensor with C_m = 1 (a scaled potential) |
| `leads` | 'none' \| 'twelve-lead' | `'none'` | Derived lead system written to ecg_leads.csv: none or twelve-lead |
| `reference` | 'potential' \| 'position' | `'potential'` | How the leads' reference points are formed: potential = Wilson terminal from the potentials, position = potentials evaluated at the derived points (needs leads = twelve-lead) |
| `sigma_b` | float | `1.0` | Bath conductivity |
