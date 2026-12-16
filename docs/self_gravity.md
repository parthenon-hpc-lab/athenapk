# Self-gravity

AthenaPK can evolve the gas under its own gravity by solving the Poisson equation

$$\nabla^2 \phi = 4\pi G\,\rho$$

on every stage of the integrator and adding the resulting acceleration $-\nabla\phi$ as
an unsplit source term to the momentum and total-energy equations. The solver is a port of the
[Artemis](https://github.com/lanl/artemis) self-gravity module and is built on
Parthenon's geometric-multigrid (GMG) infrastructure.

## Algorithm

The cell-centered fields `grav_phi` and `grav_rhs` are available in HDF5 and OpenPMD
analysis output. The gravity package holds the latest solution in `grav_phi` and uses
BiCGSTAB preconditioned by geometric multigrid to update it. Hydro and RKL2 evolve the
`cons` field, so the potential persists across their updates.

Each stage uses its starting density and cached potential for the momentum kick
$\beta\,\Delta t\,\rho\,g$, where $g$ is the face-averaged acceleration. It then
solves Poisson from the density after transport, problem mass sources, and the density
floor. That result supplies the next stage's acceleration, including the first stage
of the next step.

| Integrator | Solves per regular step | Gravity work |
|------------|------------------------|--------------|
| `rk1` | 1 | Evaluate mass flux and acceleration at the start of the step |
| `vl2` | 2 | Average step-start and new potential for each stage |
| `rk2` | 2 | Evaluate mass flux and acceleration at the same RK stage |
| `rk3` | 3 | Evaluate mass flux and acceleration at the same RK stage |

The first step of a fresh or restarted run rebuilds the potential from conserved density.
Restart files only need the hydro state for this reconstruction. Remeshing and
step-start sources that can change the density, such as split accretion, also trigger a
rebuild. These cases add one solve before the first stage. RKL2 diffusion preserves the
density and can reuse the potential.

The VL2 coupling follows [Mullen, Hanawa & Gammie (2021)](https://doi.org/10.3847/1538-4365/abcfbd),
Section 3.1. The predictor and corrector use momentum and gravity work weighted by their
stage's $\beta\,\Delta t$. The following convergence measurements are for VL2.

Verified on their test problem (§4.2.1): a Jeans-*stable* linear wave with
$\lambda/\lambda_J=1/2$ ($c_s=1/\pi$, $\rho_0=1$, $A=10^{-6}$, $\gamma=5/3$,
$4\pi G=1$, so $\omega^2=3$), evolved a quarter period to $t=\tfrac{\pi}{2\omega}$ and
compared against the analytic linear solution
$\rho = \rho_0\,[1 + A\beta\sin kx]$ with
$\beta = k^2c_s^2(1-\gamma^{-1})/\omega^2 = 8/15$:

| $N$ | $L_1(\rho)$ | order | modal-amplitude error | order |
|-----|------------|-------|-----------------------|-------|
|  32 | 1.807e-09  |       | 1.947e-09 |       |
|  64 | 4.354e-10  | 2.05  | 5.242e-10 | 1.89  |
| 128 | 1.002e-10  | 2.12  | 1.325e-10 | 1.98  |
| 256 | 2.289e-11  | 2.13  | 3.306e-11 | 2.00  |
| 512 | 5.421e-12  | 2.08  | 8.233e-12 | 2.01  |

**Energy conservation.** On a closed, uniform mesh with a converged, symmetric Poisson
solve, the time-centered work in `vl2` accounts for the change in
$W = \tfrac12\int(\rho-\bar\rho)\phi\,dV$ caused by mass fluxes. Changes in $W$ from
local mass injection, removal, or floors belong to the source's energy budget.
RK1, RK2, and RK3 integrate stage-local gravity work with their RK weights, so their total
energy budget has a time-discretization error. At coarse–fine interfaces, the work
uses flux-corrected mass fluxes and interpolated
potentials, so the uniform-mesh conservation identity does not apply there.

AthenaPK stops if the Poisson solver returns a non-finite residual or its final RMS
residual fails both the absolute tolerance and the relative tolerance times the initial
RMS residual. Set `absolute_residual_tolerance` above the round-off floor of the
residual, about $10^{-13}$ relative to the RHS in double precision.
Until Parthenon's BiCGSTAB handles a zero source, AthenaPK checks the global RHS norm
and stops before solving if it is zero or non-finite. A uniform density with
`use_swindle = true` can produce a zero source.

Within each stage, problem sources run after the gravity momentum kick and before the solve.
The `collapse_be` unsplit source resets the stage energy to the barotropic EOS,
so that problem skips the separate gravitational energy update.
A problem can mask `grav_rhs` by setting
`SelfGravity::ProblemPoissonSourceMask` in `main.cpp`. For fully periodic domains the
**Jeans swindle** (`use_swindle`) subtracts the mean density. It currently requires
one MeshData partition per rank.

## Enabling self-gravity

Self-gravity is enabled from its own block by selecting a Poisson solver. The mesh must
have multigrid enabled.

```
<parthenon/mesh>
multigrid = true          # required by the GMG-preconditioned solver

<self_gravity>
solver         = multigrid  # "none" (default) disables self-gravity
# four_pi_G   = 1.0        # optional code-unit value for runs without <units>
use_swindle    = true       # subtract mean density (default: true iff fully periodic)

# Gravity boundary conditions, per face (ix1_bc/ox1_bc/.../ix3_bc/ox3_bc).
# "default" inherits the hydro BC; "zero" imposes homogeneous Dirichlet (phi=0).
ix1_bc = zero
ox1_bc = zero
# ... etc

<self_gravity/multigrid_solver_params>
preconditioner               = Multigrid
max_iterations               = 200
residual_tolerance           = 1.0e-10
absolute_residual_tolerance  = 1.0e-10
relative_residual            = true
relative_residual_tolerance  = 1.0e-6
```

### The gravitational constant

With a [`<units>` block](units.md), AthenaPK computes the gravitational constant once
at startup. For code length, mass, and time scales $L_0$, $M_0$, and $T_0$ in CGS,
the Poisson equation uses $4\pi G_{\mathrm{CGS}} M_0 T_0^2 / L_0^3$.
If `self_gravity/four_pi_G` is also present, it must agree within a relative tolerance
of $10^{-6}$. The solver uses the value derived from the units block.

Without a units block, set `self_gravity/four_pi_G` directly in code units.
It defaults to `1.0`, the normalization used by the Jeans and Bonnor–Ebert examples.

### Input parameters

| Block | Parameter | Default | Meaning |
|-------|-----------|---------|---------|
| `<self_gravity>` | `solver` | `none` | Poisson solver. `multigrid` enables self-gravity via the GMG infrastructure; `none` disables the package. |
| `<parthenon/mesh>` | `multigrid` | `false` | Must be `true`; enables the GMG hierarchy. |
| `<self_gravity>` | `four_pi_G` | Derived from `<units>` or `1.0` | Value of $4\pi G$ in code units. An explicit value must match the units-derived value when both are supplied. |
| `<self_gravity>` | `use_swindle` | periodic? | Subtract the mean density from the RHS. Defaults to `true` for a fully periodic domain, `false` otherwise. |
| `<self_gravity>` | `{i,o}x{1,2,3}_bc` | `default` | Per-face gravity BC. `default` follows the hydro BC; `zero` = homogeneous Dirichlet. |
| `<self_gravity>` | `packed_bc` | `true` | Apply the `zero`/`neumann` $\phi$ BCs to a whole `MeshData` in one kernel per face during the solve (large GPU launch-latency saving at deep AMR; bit-identical to the per-block path). Automatically falls back to the per-block path for any other face type. |
| `<self_gravity/multigrid_solver_params>` | `preconditioner` | `Multigrid` | Krylov preconditioner. |
| `<self_gravity/multigrid_solver_params>` | `max_iterations` | Parthenon default | Maximum Krylov iterations per solve. |
| `<self_gravity/multigrid_solver_params>` | `residual_tolerance`, `relative_residual_tolerance`, `absolute_residual_tolerance` | Parthenon defaults | Convergence tolerances, see the [Parthenon solver documentation](https://parthenon-hpc-lab.github.io/parthenon/develop/src/solvers.html). |

> **Boundary-condition caveat.** Each face may be `zero` (homogeneous Dirichlet,
> $\phi=0$), `neumann` (homogeneous Neumann, $\partial\phi/\partial n=0$, e.g. a
> symmetry plane), or `default` (inherit the hydro BC; periodic faces give a periodic
> $\phi$). An **all**-Neumann domain is gauge-unfixed (the potential is then determined
> only up to an additive constant) and isolated-mass (multipole) BCs are **not**
> implemented; use `zero` Dirichlet faces for isolated collapse problems (as in
> `inputs/collapse_be.in`).

## Jeans-length refinement

The port adds a refinement criterion that keeps the local Jeans length resolved by at
least `njeans` cells (Truelove et al. 1997), which is essential for suppressing
artificial fragmentation during collapse:

```
<parthenon/mesh>
refinement = adaptive

<refinement>
type   = jeans
njeans = 8            # refine when lambda_J / dx < njeans (typically 8-16)
```

A block is flagged for refinement when $\lambda_J/\Delta x < N_{\rm Jeans}$ and for
derefinement when $\lambda_J/\Delta x > 2.5\,N_{\rm Jeans}$. Here $\Delta x$ is the
largest cell spacing among the active mesh directions, with
$\lambda_J = 2\pi c_s/\sqrt{\rho}$ (hydro) or $2\pi(c_s+v_A)/\sqrt{\rho}$ (MHD) in
$4\pi G=1$ units.

## Example problems

The following problem generators exercise the solver and ship with matching input decks.

- **`jeans`** (`src/pgen/jeans.cpp`, `inputs/jeans.in`): a uniform periodic box with a
  small sinusoidal density perturbation, used to validate the linear Jeans dispersion
  relation. The deck runs the Jeans-unstable regime; comment/uncomment `cs` for the
  stable one.
- **`gravity_slab`** (`inputs/gravity_slab.in`) initializes an exact Euler equilibrium
  with mean-subtracted self-gravity. For $k=2\pi/L_x$ and $C=4\pi G A/k^2$, its phase
  $\theta=k(x-x_{\min}-Ut)$ gives

  $$
  \rho=\rho_0+A\cos\theta,\qquad
  \phi=C(1-\cos\theta),\qquad
  p=p_0+C(\rho_0\cos\theta+\tfrac12 A\cos^2\theta).
  $$

  These profiles satisfy $\partial_x^2\phi=4\pi G(\rho-\rho_0)$ and
  $\partial_x p=-\rho\,\partial_x\phi$. For constant $U$, the profiles translate
  without changing shape, and the gas energy equation reduces to
  $U\partial_x p=-\rho U\partial_x\phi$. The initializer averages the conserved
  variables over each cell. The default deck starts the slab at rest with reflecting
  hydro walls, zero potential on the x faces, and zero potential gradient on the
  transverse faces. For the translating solution, set `problem/gravity_slab/velocity`
  to $U$, set both x faces to `periodic` in `<parthenon/mesh>`, and set the corresponding
  x faces to `default` in `<self_gravity>`.
- **`collapse_be`** (`src/pgen/collapse_be.cpp`, `inputs/collapse_be.in`): collapse of
  a marginally-stable Bonnor-Ebert sphere, driven to first-hydrostatic-core densities.
  The setup is posed entirely in code units, in the normalization of Tomida (2011):
  $4\pi G=1$, isothermal sound speed $c_s=1$, and central density of the *critical*
  Bonnor-Ebert sphere $=1$, which fixes its radius at $6.45$ and its mass at $197.561$.
  The only free parameters are then the central density `f`, the barotropic stiffening
  density `rhocrit`, the amplitude `amp` of an $m=2$ perturbation and the rotation rate
  `omegatff` in units of $1/t_{\rm ff}$; the shipped deck corresponds to a 6 M$_\odot$
  cloud at 10 K with $\rho_{\rm crit}=10^{-13}\,$g cm$^{-3}$.

  Note that despite `<hydro> eos = adiabatic`, this setup is **not** an ideal-gas run:
  its problem-specific unsplit source overwrites the thermal energy every stage
  with a barotropic equation of state, $e_{\rm th} = \rho/(\gamma-1)\sqrt{1 +
  (\rho/\rho_{\rm crit})^{2(\gamma-1)}}$, which is exactly isothermal below
  $\rho_{\rm crit}$ and stiffens to an adiabat of index $\gamma$ above it. `gamma`
  therefore only sets the stiff branch. The same source also zeroes the momentum of every
  cell outside the sphere radius once per stage, after the gravitational kick. This holds
  the ambient medium at rest but does not seal the sphere: the face fluxes are computed
  before the source is applied, from reconstructed states on both sides of $r = r_c$, so
  mass and energy still cross it. The ambient medium is a pressure bath and does not
  gravitate: as in Athena++'s collapse problem generators, the Poisson source is masked
  outside $r_c$ (`collapse_be::MaskPoissonSource`). Holding gas at rest that feels and
  exerts gravity would not be consistent.

## Validation

### Self-gravitating slab convergence

The stationary and translating configurations use an axis-aligned, single-mode
variant of the published self-gravitating sheet test. The published density profile
also includes a second harmonic and its wave vector is oblique to the grid. See
Section 3.2 of [Hanawa & Mullen (2024), *J. Phys. Conf. Ser.* 2742, 012023](https://doi.org/10.1088/1742-6596/2742/1/012023).

The `gravity_slab` regression measures volume-weighted leaf-cell errors in density,
x momentum, potential, x acceleration, and gas energy. It uses three root resolutions
for VL2, RK2, and RK3 with packed physical boundaries on uniform grids and for VL2 with
static refinement. At the middle resolution it compares VL2's packed and per-block
boundary updates on both meshes. Two advected VL2 runs exercise gravity work and live
AMR with periodic x boundaries and the corresponding per-block Poisson boundary path.
The regression checks gravity units and restart reuse and saves every configuration
in `convergence.png` for the serial and MPI CI artifacts.

### Jeans dispersion relation

The `jeans` regression test (`tst/regression/test_suites/jeans`) seeds a small
sinusoidal perturbation with zero initial velocity and checks the evolution of the
total kinetic energy against linear theory,

$$\omega^2 = k^2 c_s^2 - 4\pi G\rho_0,$$

for both the stable ($\omega^2>0$, oscillating) and unstable ($\omega^2<0$, growing)
regimes. The measured oscillation frequency and growth rate agree with the analytic
dispersion relation to within a few percent.

![Jeans dispersion validation](self_gravity/jeans_dispersion.png)

### Bonnor-Ebert collapse and cross-code comparison

The `collapse_be` setup collapses to first-core densities and, in a matched-physics
comparison, tracks the reference CT-MHD code Athena++ on the same problem. The peak
density runs away by $>5$ orders of magnitude and crosses $\rho_{\rm crit}$ at nearly
the same time in both codes, while the Jeans-length AMR criterion progressively adds
refinement levels as the core forms.

![Bonnor-Ebert collapse: peak-density evolution vs Athena++](self_gravity/collapse_be_density_evolution.png)
