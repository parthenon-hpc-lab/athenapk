# Runtime parameters

This reference covers the parameters used to set up a typical AthenaPK run with its
bundled Parthenon `v26.10`. For additional controls see the
[physics guide](../input.md) and the [Parthenon input reference](https://parthenon-hpc-lab.github.io/parthenon/v26.10/src/0_input_parameters_ref.html).

## Input syntax and overrides

An input deck contains named blocks such as `<parthenon/time>` with one `key = value`
assignment per line. A `#` starts a comment. List parameters such as output `variables`
use comma-separated values. AthenaPK reads the deck supplied via `-i`. Add command-line
overrides as `block/key=value`, with the last slash separating the block and the key.
For example, from the repository root, this command stops the Sod example at time `0.2`.

```bash
mkdir -p build-host/runs/sod-short
build-host/bin/athenaPK -i inputs/sod.in -d build-host/runs/sod-short \
  parthenon/time/tlim=0.2
```

To inspect the parameters read by a specific setup, add `-p` with an optional regular
expression matching block names. This initializes the packages and prints a parameter
table, then exits before time evolution. Choices that load data may still need the
files referenced by the input deck.

```bash
build-host/bin/athenaPK -i inputs/sod.in -p '^(hydro|parthenon/time)$'
```

## Problem selection and output names

| Block and key | Type and default | What it controls |
| --- | --- | --- |
| `<job>` `problem_id` | String, required for a built-in setup | AthenaPK problem generator, such as `sod`. See the [catalog](../standard_pgen.md) for accepted names and decks. |
| `<problem/...>` | Depends on the generator | AthenaPK initial conditions and problem-specific controls. For example, `<problem/sod>` sets `rho_l`, `rho_r`, and `x_discont`. |
| `<parthenon/job>` `problem_id` | String, `parthenon` | Parthenon filename prefix. For instance, `problem_id = demo` here changes `parthenon.prim.final.phdf` to `demo.prim.final.phdf`. |
| `<parthenon/job>` `archive_parameters` | Boolean, `false` | Write the interpreted run parameters to `parthinput.archive` at startup. |
| `<parthenon/job>` `archive_timestamp` | Boolean, `false` | Append a UTC timestamp to the archive name when archiving is enabled. |
| `<parthenon/job>` `check_orphans` | String, `initially` | Warn about unused input keys on new runs. `always` also checks restarts. `never` disables the warning. |

## Mesh, blocks, and boundaries

Parthenon divides the root grid into meshblocks. For example, the Sod deck uses
`nx1 = 256` in `<parthenon/mesh>` and `nx1 = 64` in `<parthenon/meshblock>`, giving four
blocks. Each active grid dimension must be evenly divisible by its block dimension.

| Block and key | Type and default | What it controls |
| --- | --- | --- |
| `<parthenon/mesh>` `nx1`, `nx2`, `nx3` | Integers, required | Cell counts across the root grid. Set `nx2` and `nx3` to `1` for 1D. For 2D, set `nx3 = 1` and use an active `x2` dimension. |
| `<parthenon/mesh>` `x1min`, `x1max`, `x2min`, `x2max`, `x3min`, `x3max` | Reals, required | Bounds in code coordinates. Supply bounds even for inactive dimensions. |
| `<parthenon/mesh>` `ix1_bc`, `ox1_bc`, `ix2_bc`, `ox2_bc`, `ix3_bc`, `ox3_bc` | Strings, `outflow` | Inner and outer boundary conditions. `periodic` and `outflow` apply to hydro and MHD. Consult the [boundary guide](../input.md#boundary-conditions) for reflecting hydro and problem-specific boundaries. |
| `<parthenon/mesh>` `nghost` | Integer, `2` | Ghost cells per block face. `ppm` and `wenoz` require at least three. See [reconstruction](../input.md#reconstruction). |
| `<parthenon/meshblock>` `nx1`, `nx2`, `nx3` | Integers, matching root-grid sizes | Cell counts per block. Active block dimensions must be even with SMR or AMR. |
| `<parthenon/mesh>` `packs_per_rank` | Integer, `1` | Number of groups of blocks processed per MPI rank. This overrides `pack_size` if both are set. |
| `<parthenon/loadbalancing>` `balancer` | String, `default` | MPI load balancing. The default assigns roughly equal numbers of blocks to each rank. An application can supply block costs with `manual`. |

See the [Parthenon mesh and refinement guide](https://parthenon-hpc-lab.github.io/parthenon/v26.10/src/amr.html)
and [load balancing reference](https://parthenon-hpc-lab.github.io/parthenon/v26.10/src/load_balancing.html).
Use `packs_per_rank` to tune block grouping. AthenaPK reads the legacy `pack_in_one`
setting for input compatibility.

### Mesh refinement

| Block and key | Type and default | What it controls |
| --- | --- | --- |
| `<parthenon/mesh>` `refinement` | String, `none` | Use `static` for fixed refined regions or `adaptive` for runtime changes. |
| `<parthenon/mesh>` `numlevel` | Integer, `1` | AMR level count including the root grid. Use `3` for up to two refinements above the root, each doubling resolution along active axes. |
| `<parthenon/static_refinement#>` `level`, `x1min`, `x1max`, and optional `x2` and `x3` bounds | Integer level and real coordinates | Parthenon static region. Supply `level` and the `x1` bounds for each numbered block. `level = 1` gives twice the root resolution. |
| `<parthenon/refinement#>` `method`, `field` | Strings, required per criterion | Parthenon AMR criteria. The [image blast deck](../../inputs/blast_image.in) uses `method = derivative_order_2`, `field = cons`, and `vector_i = 0` to refine on density. |
| `<parthenon/refinement#>` `refine_tol`, `derefine_tol`, `max_level` | Reals `0.5`, `0.05`, and integer `numlevel` | Per-criterion thresholds and level limit, still subject to the global maximum. |
| `<refinement>` `type` | String, `unset` | AthenaPK criterion. Available choices include `pressure_gradient`, `xyvelocity_gradient`, `maxdensity`, `jeans`, and `user` for a problem-specific callback. Set the associated thresholds. The [3D AMR blast deck](../../inputs/blast_3d_amr.in) and [Jeans refinement guide](../self_gravity.md#jeans-length-refinement) give examples. |

## Time stepping

All of these keys are in `<parthenon/time>`. Time values are in code units.

| Key | Type and default | What it controls |
| --- | --- | --- |
| `integrator` | String, required | Main hydro integrator. AthenaPK supports `rk1`, `rk2`, `rk3`, and `vl2`. Some physics settings restrict the combinations available. |
| `cfl` | Real, `0.3` | AthenaPK's dimensionless safety factor for the hyperbolic timestep. The Sod example sets `0.5`. |
| `tlim`, `nlim` | Real, no finite limit by default. Integer, `-1`. | Stop at the first time or nonnegative cycle limit reached. Specify a finite `tlim` or a cycle limit for an ordinary run. |
| `dt_ceil`, `dt_init` | Reals, no effective upper limit by default | Cap the timestep or only the first timestep, respectively. |
| `dt_factor` | Real, `2.0` | Limit the timestep's growth relative to the preceding step. |
| `ncycle_out`, `ncycle_out_mesh` | Integers, `1` and `0` | Cycle intervals for stdout progress and mesh diagnostics. Zero disables the corresponding periodic diagnostic. |

## Physics options

| Block and key | Type and default | What it controls |
| --- | --- | --- |
| `<hydro>` `fluid` | String, `euler` | `euler` for hydro or `glmmhd` for MHD. |
| `<hydro>` `eos`, `gamma` | String and real, required | Set `eos = adiabatic` and the dimensionless adiabatic index, such as `gamma = 1.4` for Sod. |
| `<hydro>` `riemann`, `reconstruction` | Strings, required | Select a valid solver and reconstruction for the fluid. See the [solver options](../input.md#riemann-solvers) and [ghost-zone requirements](../input.md#reconstruction). |
| `<units>` `code_length_cgs`, `code_mass_cgs`, `code_time_cgs` | Reals, `1` each if the block exists | Base units in cm, g, and s. Set all three explicitly for physical setups. See [code units](../units.md). |
| `<diffusion>` `integrator` | String, `none` | `unsplit` or `rkl2` when using conduction, viscosity, or resistivity. See [diffusion settings](../input.md#diffusive-processes). |
| `<cooling>` `enable_cooling` | String, `none` | `tabular` uses a cooling table and requires `<units>` and `hydro/He_mass_fraction`. See [cooling settings](../input.md#cooling). |
| `<tracers>` `enabled`, `advection_method` | Boolean `false` and string `vinterp` | Enable tracers and choose a transport scheme. See [tracer seeding, advection, and output](../input.md#tracers). |
| `<self_gravity>` `solver` | String, `none` | Use `multigrid` with `parthenon/mesh/multigrid=true`. The [self-gravity guide](../self_gravity.md) covers boundaries, solver controls, and supported setups. |

## Outputs

Use a numbered `<parthenon/output#>` block per output stream. The
[output and restart reference](outputs.md) covers cadence, field selection,
checkpoints, history, and available readers.
