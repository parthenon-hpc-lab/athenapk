<!-- This file was made in part with generative AI. -->

# Self-gravity

AthenaPK can evolve gas under its own gravity on Cartesian meshes with uniform resolution,
static mesh refinement (SMR), or adaptive mesh refinement (AMR). It solves a Poisson
equation for the gravitational potential and uses the resulting acceleration to update
gas momentum and energy.

The implementation is a port of the Artemis self-gravity module. By default, the
BiCGSTAB solve uses Parthenon's geometric multigrid (GMG) solver as its preconditioner.
[Artemis](https://github.com/lanl/artemis), [Parthenon solvers](https://parthenon-hpc-lab.github.io/parthenon/develop/src/solvers.html).

## Enable self-gravity

Set `parthenon/mesh/multigrid = true` and select `self_gravity/solver = multigrid`.
Without a `<self_gravity>` block, the solver defaults to `none`.

```text
<parthenon/mesh>
multigrid = true

<self_gravity>
solver = multigrid

<self_gravity/multigrid_solver_params>
preconditioner = Multigrid
max_iterations = 200
absolute_residual_tolerance = 1.0e-10
relative_residual_tolerance = 1.0e-6
```

The potential is updated once per hydro stage. The first step of a fresh or restarted run,
a step after remeshing, and steps with split sources that may change the starting density
need one additional potential update before their first stage.

### Gravitational constant

With a [`<units>` block](units.md), AthenaPK computes $4\pi G$ in code units at startup.
For length, mass, and time units $L_0$, $M_0$, and $T_0$ in CGS, the result is
$4\pi G_{\mathrm{CGS}} M_0 T_0^2 / L_0^3$. All three unit scales must be positive and
finite. If you also specify `self_gravity/four_pi_G`, it must match the units-derived
value within a relative tolerance of $10^{-6}$.

Without a `<units>` block, you can set `self_gravity/four_pi_G` directly in code units.
It must be positive and finite and defaults to `1.0`.

### Gravity boundary conditions

Set gravity boundaries on each face in `<self_gravity>` using `ix1_bc`, `ox1_bc`,
`ix2_bc`, `ox2_bc`, `ix3_bc`, and `ox3_bc`.

| Value | Boundary condition |
|-------|--------------------|
| `default` | Inherit the mesh boundary condition. Periodic mesh faces give periodic potential. |
| `zero` | Set the potential to zero at the face. |
| `neumann` | Set the normal derivative of the potential to zero at the face. |

Use `default` on periodic mesh faces and set `zero` or `neumann` explicitly on
reflecting hydro faces. An outflow mesh face can use any of the three gravity settings.
Custom hydro boundary callbacks are currently unsupported with self-gravity because
they need to be verified on data containing only gravity fields.

Fully periodic runs require `use_swindle = true`, which subtracts the volume-weighted mean
density from the Poisson source. This option defaults to `true` when all active mesh faces
are periodic, and to `false` otherwise. Mean subtraction currently requires one
MeshData partition per rank, which is the default when `pack_size` and `packs_per_rank`
are unset.

An all-Neumann or fully periodic domain determines the potential up to an additive
constant and requires a source with zero volume integral. The Bonnor–Ebert example uses
zero potential on the faces of a large box to approximate isolated gravity. Isolated
multipole boundary conditions are unavailable.

`packed_bc` defaults to `true` and batches physical boundary updates when every active
face uses `zero` or `neumann`. Set `packed_bc = false` to use per-block updates. Any active
face using `default` selects the per-block path automatically.

### Solver controls and diagnostics

Settings in `<self_gravity/multigrid_solver_params>` are passed to Parthenon. The solve
must meet either `absolute_residual_tolerance` or `relative_residual_tolerance` times
the initial RMS residual. Explicit absolute and relative tolerances can both be active.

AthenaPK stops if a residual is non-finite or the solve misses both tolerances. The error
reports the residual and required tolerance. If the assembled source is zero throughout
the mesh, AthenaPK sets the potential to zero and skips BiCGSTAB. This can occur for
uniform density with mean subtraction. A non-finite squared source norm or a squared norm
that underflows to zero for a nonzero source remains an error.

## Input parameter summary

| Block | Parameter | Default | Meaning |
|-------|-----------|---------|---------|
| `<self_gravity>` | `solver` | `none` | Set to `multigrid` to enable self-gravity. |
| `<self_gravity>` | `four_pi_G` | From `<units>`, or `1.0` without units | Gravitational constant $4\pi G$ in code units. An explicit value must agree with the units-derived value when both are supplied. |
| `<self_gravity>` | `use_swindle` | `true` when all active mesh faces are periodic, `false` otherwise | Subtract the volume-weighted mean density from the Poisson source. Required on fully periodic meshes. |
| `<self_gravity>` | `{i,o}x{1,2,3}_bc` | `default` | Per-face potential boundary condition. Choose `default`, `zero`, or `neumann`. |
| `<self_gravity>` | `packed_bc` | `true` | Batch boundary updates when every active face uses `zero` or `neumann`. |
| `<parthenon/mesh>` | `multigrid` | `false` | Build the GMG hierarchy. Set to `true` when self-gravity is enabled. |
| `<parthenon/mesh>` | `pack_size`, `packs_per_rank` | `pack_size` unset, one pack per rank | Control mesh packing. Mean subtraction requires one pack per rank. |
| `<parthenon/mesh>` | `refinement`, `numlevel` | `none`, `1` | Select mesh refinement and, for AMR, the maximum number of levels including the root. |
| `<parthenon/time>` | `integrator` | Required | Select the hydro integrator. VL2 uses time-centered gravity work. |
| `<units>` | `code_length_cgs`, `code_mass_cgs`, `code_time_cgs` | `1.0` each within a supplied `<units>` block | Positive, finite code-unit scales in centimetres, grams, and seconds. |
| `<refinement>` | `type` | `unset` | Set to `jeans` for Jeans-length AMR. |
| `<refinement>` | `njeans` | Required when `type = jeans` | Minimum target number of cells per Jeans length. |

The following options belong to `<self_gravity/multigrid_solver_params>`.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `precondition` | `true` | Enable the BiCGSTAB preconditioner. |
| `preconditioner` | `Multigrid` | Choose `Multigrid`, `Diagonal`, or `None`. |
| `max_iterations` | `1000` | Maximum BiCGSTAB iterations per solve. |
| `residual_tolerance` | `1.0e-12` | Fallback value for the residual tolerance selected by `relative_residual`. |
| `relative_residual` | `false` | Use `residual_tolerance` as the relative fallback when `true`, or the absolute fallback when `false`. |
| `absolute_residual_tolerance` | `residual_tolerance` when `relative_residual = false`, `0.0` otherwise | Absolute RMS residual threshold. |
| `relative_residual_tolerance` | `residual_tolerance` when `relative_residual = true`, `0.0` otherwise | RMS residual threshold as a fraction of the initial RMS residual. |
| `print_per_step` | `false` | Print residuals during each solve. |
| `volume_weight` | `false` | Weight fields by cell volume in the solver's dot products. |
| `do_FAS` | `true` | Use the multigrid full approximation scheme, required for AMR. |
| `smoother` | `SRJ2` | Default pre- and post-smoother. Choose `SRJ1`, `SRJ2`, or `SRJ3`. |
| `presmoother`, `postsmoother` | Value of `smoother` | Override the smoother before restriction or after prolongation. |
| `max_coarsenings` | Mesh hierarchy limit | Cap the number of coarsenings in the multigrid preconditioner. |
| `block_interior_prolongation` | `Linear` | Choose `Linear`, `Constant`, `Kwak`, or `MetadataDefault` for block-interior prolongation. |

## Output and restart

Use `grav_phi` for the cell-centered potential and `grav_rhs` for the Poisson source in
HDF5 or OpenPMD analysis output. For example, set `variables = prim, grav_phi, grav_rhs`
in an output block. On restart, AthenaPK reconstructs the potential from the saved
conserved density before the first gravity update.

## Jeans-length refinement

On adaptive meshes, use `refinement/type = jeans` to resolve the local Jeans length.
For example, to request at least eight cells across it, use

```text
<parthenon/mesh>
refinement = adaptive

<refinement>
type = jeans
njeans = 8
```

An enabled self-gravity solver supplies the gravitational constant for this criterion.
A block is tagged for refinement if any cell has fewer than `njeans` cells per Jeans
length, measured along the active direction with the largest spacing. The block is
tagged for derefinement if every cell exceeds `2.5 * njeans`.

## Example problems

- [`inputs/jeans.in`](../inputs/jeans.in) runs a small sinusoidal density perturbation in
  a periodic box. The default `problem/jeans/cs = 0.1` gives a growing perturbation.
  Set `cs = 1.0` to run the oscillating case.
- [`inputs/gravity_slab.in`](../inputs/gravity_slab.in) starts a sinusoidal slab in
  hydrostatic equilibrium with mean-subtracted self-gravity. The deck uses reflecting
  hydro walls, zero potential on the x faces, and zero potential gradient on the
  transverse faces. For a translating slab, set `problem/gravity_slab/velocity`, make
  both x faces `periodic` in `<parthenon/mesh>`, and set the corresponding gravity
  faces to `default`.
- [`inputs/collapse_be.in`](../inputs/collapse_be.in) follows a Bonnor–Ebert sphere
  toward first-core densities using Jeans-length refinement. The problem assumes
  $4\pi G=1$ and an isothermal sound speed of 1 in code units. `f` scales the central
  density relative to the critical sphere, `rhocrit` sets the density at which the
  barotropic gas stiffens, and `amp` and `omegatff` set the optional $m=2$ perturbation
  and rotation. An MHD run can also set a uniform vertical `B0z`. The ambient gas
  supplies pressure at the cloud surface, with its momentum reset to zero and its
  density excluded from the Poisson source outside the initial cloud radius.

The [implementation and validation record](plan_histories/164_self_gravity.md)
describes the solver, its time integration, and the convergence tests.
