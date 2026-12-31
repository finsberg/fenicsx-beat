# CLI configuration reference

Generated from `beat.cli.config` and `beat.cli.sources` by `scripts/gen_cli_reference.py` -- do not edit.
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

## `[activation]`

### ActivationConfig

How the tissue is activated. Without this table only the cell model's own stimulus, if it
has one, activates it.

The keys of the methods not in use are allowed and ignored, so that `method` alone switches
between them.

| Field | Type | Default | Description |
|---|---|---|---|
| `file` | path (optional) | – | A recipe with the sources (`[[source]]`, `[eikonal]`) in a file of its own, relative to the config's folder, for configs that share them. Not with `source` or `eikonal` |
| `source` | list[BoxSource \| PointSource \| MarkerSource \| RandomEndocardialSource \| DurrerSource \| FieldSource] | `[]` | The `[[activation.source]]` tables: where and when the tissue is activated. stimulus and eikonal need at least one, or `file` |
| `eikonal` | EikonalConfig (optional) | – | eikonal: the velocities. Required unless the only source is a `field` |
| `method` | 'stimulus' \| 'eikonal' \| 'prescribed' | **required** | stimulus = a current in the PDE from the sources; eikonal = a foot current in the cells at the times of an eikonal solve from them; prescribed = the cell model's own stimulus, at the times of the field `times` |
| `start` | Quantity | `'0 ms'` | When the first beat starts; added to every source's and field's time |
| `period` | Quantity (optional) | – | If set, activate again every period |
| `amplitude` | str (optional) | – | stimulus: current density of every source. uA/cm**3 for box, point, random_endocardial and a marker on cells, uA/cm**2 for a marker on facets (required, for any mesh dimension); durrer and field sources take uA/cm**2 of membrane, 40 by default, or uA/cm**3 |
| `duration` | Quantity | `'2 ms'` | stimulus: how long each source is on |
| `foot` | FootConfig | `FootConfig(A=0.91, tau_F=Quantity(0.25, "millisecond"), V_th=-30.0, duration=Quantity(5, "millisecond"))` | eikonal: the foot current |
| `times` | str (optional) | – | prescribed: name of a scalar P1 field of activation times (a `[fields.<name>]` table or the geometry's). Required by prescribed |
| `start_parameter` | str (optional) | – | prescribed: the cell model's parameter for the start of its stimulus. Default: found by name |
| `period_parameter` | str (optional) | – | prescribed: the cell model's parameter for the period of its stimulus. Default: found by name |

### FootConfig

The exponential foot current (beat.reaction_eikonal.ExponentialFoot) that starts the
action potential at each node's activation time. Read by `method = "eikonal"`.

| Field | Type | Default | Description |
|---|---|---|---|
| `A` | float | `0.91` | Amplitude (mV) |
| `tau_F` | Quantity | `'0.25 ms'` | Time constant |
| `V_th` | float | `-30.0` | The foot stops at this potential (mV) |
| `duration` | Quantity | `'5 ms'` | Longest time the foot is on |

## `[[activation.source]]`

### BoxSource (`box`)

The cells wholly inside a box.

| Field | Type | Default | Description |
|---|---|---|---|
| `time` | Quantity | `'0 ms'` | When the source starts, after the start of each beat |
| `type` | 'box' | `'box'` |  |
| `min` | list[float] | **required** | Lower corner, in the mesh unit |
| `max` | list[float] | **required** | Upper corner, in the mesh unit |

### PointSource (`point`)

The cells whose midpoint is within `radius` of a point, and always the nearest cell.

| Field | Type | Default | Description |
|---|---|---|---|
| `time` | Quantity | `'0 ms'` | When the source starts, after the start of each beat |
| `type` | 'point' | `'point'` |  |
| `point` | list[float] | **required** | Position, in the mesh unit |
| `radius` | Quantity | `'0 mm'` | Radius around the point; 0 is one cell |

### MarkerSource (`marker`)

The facets or the cells with a marker.

| Field | Type | Default | Description |
|---|---|---|---|
| `time` | Quantity | `'0 ms'` | When the source starts, after the start of each beat |
| `type` | 'marker' | `'marker'` |  |
| `marker` | str | **required** | Facet or cell marker name from the geometry |

### RandomEndocardialSource (`random_endocardial`)

Random endocardial points, each with a random delay (a crude Purkinje network).

| Field | Type | Default | Description |
|---|---|---|---|
| `time` | Quantity | `'0 ms'` | When the source starts, after the start of each beat |
| `type` | 'random_endocardial' | `'random_endocardial'` |  |
| `markers` | list[str] (optional) | – | Facet markers of the endocardium. Default: ["ENDO"] if present, else ["LV_ENDO", "RV_ENDO"] (UKB) if present, else ["LV", "RV"] (BiV ellipsoid) |
| `num_points` | int | `200` |  |
| `delay_range` | tuple[Quantity, Quantity] | `('0 ms', '4 ms')` | Range of the points' delays, added to `time`. Under eikonal a point that the wave from the others reaches first still keeps its own delay |
| `seed` | int | `0` |  |
| `tol` | float | `1.0` | The cells whose midpoint is within this distance of a point along every axis start with it, in the mesh unit |

### DurrerSource (`durrer`)

The endocardial activation of both ventricles from Durrer's early sites
(beat.activation_sequence.EndocardialActivation).

| Field | Type | Default | Description |
|---|---|---|---|
| `time` | Quantity | `'0 ms'` | When the source starts, after the start of each beat |
| `type` | 'durrer' | `'durrer'` |  |
| `anterior` | AnteriorRegion \| AnteriorPoint | **required** | What lies in front of the heart, such as the pulmonary valve: `{ region = ... }` or `{ point = [...] }` |
| `velocity` | Quantity | `'2 mm/ms'` | Conduction velocity along the endocardium (a bare number is mm/ms) |
| `max_height` | float | `0.85` | Endocardium above this height (0 at the apex, 1 at the base) is not a source |
| `cells` | 'myocardium' \| 'all' | `'myocardium'` | 'myocardium' leaves out the endocardial facets that belong to no cell of the myocardium, only to a valve region or a bath |

### AnteriorRegion

| Field | Type | Default | Description |
|---|---|---|---|
| `region` | str | **required** | Cell marker whose volume centroid is the anterior point |

### AnteriorPoint

| Field | Type | Default | Description |
|---|---|---|---|
| `point` | list[float] | **required** | The anterior point, in the mesh unit |

### FieldSource (`field`)

Each point starts at the time a field gives.

| Field | Type | Default | Description |
|---|---|---|---|
| `time` | Quantity | `'0 ms'` | When the source starts, after the start of each beat |
| `type` | 'field' | `'field'` |  |
| `field` | str | **required** | Name of a scalar P1 field of times (a `[fields.<name>]` table or the geometry's), in ms unless its `unit` says otherwise |

## `[activation.eikonal]`

### EikonalConfig

Read only by `method = "eikonal"`.

| Field | Type | Default | Description |
|---|---|---|---|
| `velocity` | EikonalVelocity | **required** |  |
| `latency` | Quantity | `'0 ms'` | Added to every time the eikonal solve gives (not to a `field` source's) |

### EikonalVelocity

| Field | Type | Default | Description |
|---|---|---|---|
| `fibre` | Quantity | **required** | Conduction velocity along the fibres (a bare number is mm/ms). Alone it needs isotropic fibres |
| `sheet` | Quantity (optional) | – | Conduction velocity along the sheets |
| `normal` | Quantity (optional) | – | Conduction velocity along the sheet normal. Default: `sheet` |

## `[solver]`

### SolverConfig

| Field | Type | Default | Description |
|---|---|---|---|
| `dt` | Quantity | `'0.05 ms'` |  |
| `splitting` | 'godunov' \| 'strang' | `'strang'` | Operator splitting: 'godunov' (first order) or 'strang' (second order with a second-order cell.scheme and solver.pde.theta = 0.5) |
| `merge_half_steps` | bool (optional) | – | Merge consecutive Strang ODE half-steps: still second order at Godunov's cost per step, with a larger error than plain Strang at the same dt. The state is synchronized at every save and checkpoint. Default: true for splitting = 'strang', false for 'godunov' |
| `end_time` | Quantity (optional) | – | Simulated end time. Give either this or num_beats and BCL |
| `num_beats` | int (optional) | – | Run length in beats: end time = num_beats x BCL |
| `BCL` | Quantity (optional) | – | Basic cycle length, only used for the run length (num_beats x BCL). It does not pace anything: set `[activation] period` for that |
| `pde` | ThetaPDE \| IrksomePDE \| NoPDE | `ThetaPDE(type='theta', theta=0.5, linear_solver='iterative', lump_mass=False)` |  |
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

### NoPDE (`none`)

No diffusion: the cells are stepped on their own. For `[activation] method = "eikonal"`
(reaction-eikonal without the PDE), `"prescribed"` or the cell model's own stimulus.

| Field | Type | Default | Description |
|---|---|---|---|
| `type` | 'none' | `'none'` |  |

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
| `unit` | str (optional) | – | The unit of the values. Applied to a field of times (ms without a unit); otherwise informational (a cell parameter takes the values in its own unit) |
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

## `activation.toml`

### Recipe

The whole file that `activation.file` names: the tables of `[activation]` above.

The mesh unit of the coordinates is the one a `type = "file"` geometry records, else
`geometry.unit` of the config.

| Field | Type | Default | Description |
|---|---|---|---|
| `source` | list[BoxSource \| PointSource \| MarkerSource \| RandomEndocardialSource \| DurrerSource \| FieldSource] | **required** | The `[[source]]` tables |
| `eikonal` | EikonalConfig (optional) | – |  |
