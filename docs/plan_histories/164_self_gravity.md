# Self-gravity implementation and validation

This record describes the self-gravity feature branch. Input parameters, output fields,
and example run configurations are in the [user guide](../self_gravity.md).

## Poisson operator and boundary conditions

The port adapts the Artemis self-gravity module and Parthenon's `poisson_gmg` example.
AthenaPK registers the package even when self-gravity is disabled, then adds gravity
fields and tasks only when `solver = multigrid`. The implementation uses uniform
Cartesian coordinates. [Artemis](https://github.com/lanl/artemis),
[package initialization](../../src/self_gravity/self_gravity.cpp).

The cell-centered potential satisfies

$$
\nabla^2\phi = (4\pi G)\rho_{\mathrm{src}}, \qquad \mathbf{g}=-\nabla\phi.
$$

The discrete operator constructs face fluxes $-\nabla\phi$ and takes their negative
finite-volume divergence. Its diagonal has the sign of the Laplacian and is exact on
a uniform grid. On the leaf grid, coarse–fine flux correction makes the flux through a
coarse face agree with the sum through the fine faces. Composite multigrid levels use
their own coarse–fine treatment. The gravity fields register linear prolongation and
average restriction for refinement transfers. [Discrete operator](../../src/self_gravity/poisson_equation.hpp).

Parthenon's BiCGSTAB solver uses geometric multigrid by default as a preconditioner.
The stand-alone multigrid option was removed after its V-cycles stalled above tolerance
on adaptive grids during development. AthenaPK requires the mesh multigrid hierarchy
when gravity is enabled. [Solver construction](../../src/self_gravity/self_gravity.cpp).

The solver's packed physical boundary path handles zero Dirichlet faces by odd
reflection and homogeneous Neumann faces by copying the nearest interior cell. It
launches one kernel per physical face per pack and applies faces in the same order as
Parthenon's per-block path. On multigrid composite grids it maps pack entries to mesh
blocks by global ID because the potential can be allocated on only a subset of blocks.
Coarse-buffer updates are limited to blocks with coarser neighbors. Any active face set
to `default`, or `packed_bc = false`, selects the per-block boundary path during the
solve. The final potential exchange uses Parthenon's regular boundary tasks.
[Boundary implementation](../../src/self_gravity/poisson_equation.hpp),
[solve tasks](../../src/self_gravity/self_gravity_driver.cpp).

Startup validation checks active mesh faces. Periodic faces inherit the mesh topology
through `default`, and reflecting hydro faces require an explicit gravity condition
because their mesh callback fills only `cons`. Custom hydro callbacks require verification
on gravity-only containers before they can be used with self-gravity. The fully periodic
check ignores inactive directions when selecting and validating mean subtraction.
[Boundary validation](../../src/self_gravity/self_gravity.cpp).

## Source assembly and solver checks

The source uses the current conserved density. With `use_swindle`,
$\rho_{\mathrm{src}}=\rho-\bar\rho$, where $\bar\rho=\sum_i\rho_i V_i/\sum_i V_i$
over active leaf cells and ranks. The mean is computed inside each partition's RHS
task, so one partition per rank is required in this mode. This ensures both a global
mean and one matching reduction per rank. After subtracting the mean, the optional
`ProblemPoissonSourceMask` callback can modify `grav_rhs`. The task then copies the
assembled interior source into the solver's RHS container. [RHS task](../../src/self_gravity/self_gravity.cpp).

The pre-solve check reduces the global squared norm of the assembled RHS, including
any problem mask, using BiCGSTAB's `volume_weight` setting. If the norm is zero, a
second reduction checks for nonzero cells whose contribution could have underflowed.
For an identically zero RHS, AthenaPK clears the interior potential in the solver's
warm-start container and skips the Krylov solve. The usual ghost exchange and copy
to `base` publish the zero solution. A non-finite squared norm or a squared norm that
underflows to zero stops the run before entering BiCGSTAB. After a nonzero-source solve,
AthenaPK requires a finite initial and final RMS residual and applies the same stopping
threshold as the solver,

$$
r_{\mathrm{final}} < \max(\epsilon_{\mathrm{abs}},\epsilon_{\mathrm{rel}}\,r_{\mathrm{initial}}).
$$

The iteration cap alone can end the Krylov loop. AthenaPK checks the residual before
exchanging or publishing the resulting potential. [RHS and residual checks](../../src/self_gravity/self_gravity_driver.cpp).

`SelfGravity::Initialize` resolves $4\pi G$ once. A `<units>` block supplies the
positive, finite CGS unit scales, which `Units` uses to compute the code-unit value.
An explicit code-unit input must agree with the derived value to within $10^{-6}$
relative to the larger value. Without units, an explicit value takes precedence over
the unitless default of 1. An older checkpoint's runtime-inserted default is recognized
by its parameter comment. The resolved package value is used by Poisson, the slab
initializer, the Bonnor–Ebert normalization check, and Jeans refinement.
[Unit resolution](../../src/self_gravity/self_gravity.cpp), [unit conversion](../../src/units.hpp).

## Time integration and potential lifetime

`grav_phi` is a derived, cell-centered field carrying the most recently solved potential
and its ghosts. `grav_rhs` is a derived, single-copy field for the assembled Poisson
source. VL2's time-centered work also uses the single-copy `grav_phi0`, which stores the
step-start potential and ghosts. The fields use underscore names for OpenPMD output.
Hydro and RKL2 use shallow `cons`-only views for flux updates and refluxing. RKL2 leaves
density unchanged and can reuse the potential. [Gravity fields](../../src/self_gravity/self_gravity.cpp),
[hydro task graph](../../src/hydro/hydro_driver.cpp).

At the start of a step, `AddStepStartTasks` rebuilds the potential on the first step of
a fresh or restarted run, after remeshing, or when the driver detects a step-start source
that may change density. The latter covers removal of accreted gas and a registered
problem-specific Strang source. The update is scheduled after the initial split tasks.
Gravity fields are reconstructed from conserved density on restart. A regular step reuses
the previous step's final potential. After any rebuild, VL2 saves the step-start field
in `grav_phi0`. [Cache and restart logic](../../src/self_gravity/self_gravity_driver.cpp),
[split-source scheduling](../../src/hydro/hydro_driver.cpp).

The stage order is as follows.

1. Compute hydro fluxes, apply first-order flux correction if enabled, and reflux at
   coarse–fine interfaces. Update the conserved state using the stage weights.
2. Apply the gravity momentum kick using the stage-start density from `prim` and the
   stage-start potential. For Runge–Kutta, apply gravity work with that potential and
   the stage's corrected mass fluxes.
3. Run unsplit problem sources. On the final stage, also run the trailing split
   sources. Apply any density floor before assembling the source for Poisson.
4. Compute the new potential, exchange its ghosts, and copy the field back to the
   base state. For VL2, evaluate the work using the average of the step-start and new
   potential and the current stage's corrected mass fluxes.
5. Exchange hydro boundaries and regenerate primitives for the next stage.

The explicit Poisson task makes the source independent of package callback ordering.
The new solution supplies the next stage's acceleration, including the first stage of
the next step. [Stage scheduling](../../src/hydro/hydro_driver.cpp),
[gravity source terms](../../src/self_gravity/self_gravity.cpp).

| Integrator | Potential updates per regular step | Potential used for work |
|------------|------------------------------------|-------------------------|
| `rk1` | 1 | Step-start potential |
| `vl2` | 2 | Average of step-start and updated potential in each stage |
| `rk2` | 2 | Stage-start potential |
| `rk3` | 3 | Stage-start potential |
| `rk34` | 4 | Stage-start potential |
| `rk4` | 5 | Stage-start potential |

A cache rebuild adds one potential update. Each update uses one BiCGSTAB solve when
the source is nonzero. The `rk34` and `rk4` entries describe routing through the shared
stage-local work path. The slab convergence matrix covers `vl2`, `rk2`, and
`rk3`. [Parthenon stage counts](https://github.com/parthenon-hpc-lab/parthenon/blob/v26.10/src/time_integration/low_storage_integrator.cpp).

### Momentum and energy work

For each active direction the momentum source is $\beta\Delta t\,\rho$ times the
average of the two face accelerations, with $g_{i+1/2}=-(\phi_{i+1}-\phi_i)/\Delta x$.
The energy source is $\beta\Delta t$ times the average of $F_\rho g$ over the two faces
in each direction. $F_\rho$ is the mass flux used by the continuity update. VL2 applies
the time-centered work of Section 3.1 of Mullen, Hanawa & Gammie, using the step-start
potential as the reference for both predictor and corrector. Runge–Kutta methods
integrate the stage-local work with the same weights as their hydro update and require
no stored combination of gravity mass fluxes. [Source kernels](../../src/self_gravity/self_gravity.cpp),
[Mullen, Hanawa & Gammie (2021)](https://doi.org/10.3847/1538-4365/abcfbd).

On a closed uniform mesh with a converged symmetric Poisson operator, time-centered
VL2 work balances the transport-driven change in
$W=\tfrac12\sum_i\rho_{\mathrm{src},i}\phi_i V_i$. Changes due to local mass injection,
removal, and floors belong to the respective source energy budgets. Stage-local work
has a time-discretization error in the total-energy budget. Coarse–fine interfaces use
flux-corrected mass fluxes and interpolated potentials, outside the uniform-grid
conservation identity.

## Jeans refinement and the Bonnor–Ebert source

Jeans refinement uses $\lambda_J=2\pi c_s/\sqrt{(4\pi G)\rho}$ for hydro. For MHD, it
replaces $c_s$ with $c_s+v_A$, where $v_A=|\mathbf B|/\sqrt{\rho}$ in AthenaPK's magnetic
units. For each block it reduces the minimum of $\lambda_J/\Delta x$, taking $\Delta x$
from the widest active mesh direction. A value below `njeans` tags for refinement, a
value above `2.5 * njeans` tags for derefinement, and intermediate values keep the
current level. [Refinement criterion](../../src/refinement/jeans.cpp).

The collapse generator uses the critical Bonnor–Ebert normalization with $4\pi G=1$,
$c_s=1$, critical central density 1, radius 6.45, and mass 197.561. Its unsplit source
resets the thermal energy density to the barotropic value

$$
e_{\rm th}=\frac{\rho}{\gamma-1}\sqrt{1+(\rho/\rho_{\rm crit})^{2(\gamma-1)}}.
$$

This produces an isothermal branch below the transition and an adiabatic branch at high
density. `ProblemResetsEnergy` selects the gravity momentum update without separate
thermal work for this problem. The same source resets momentum outside the initial
sphere radius after the gravity kick. Fluxes through the cloud surface still transport
mass and energy. `MaskPoissonSource` removes the ambient pressure bath from the gravity
source outside that fixed radius. [Bonnor–Ebert generator](../../src/pgen/collapse_be.cpp),
[callback registration](../../src/main.cpp).

## Validation

### Analytic slab regression

The stationary and translating configurations use an axis-aligned, single-mode variant
of the self-gravitating sheet test. The published test also includes a second density
harmonic and uses an oblique wave vector. [Hanawa & Mullen (2024), Section 3.2](https://doi.org/10.1088/1742-6596/2742/1/012023).

Set $k=2\pi/L_x$, $C=4\pi G A/k^2$, and $\theta=k(x-x_{\min}-Ut)$. The exact profiles are

$$
\rho=\rho_0+A\cos\theta,\qquad
\phi=C(1-\cos\theta),\qquad
p=p_0+C(\rho_0\cos\theta+\tfrac12 A\cos^2\theta).
$$

These satisfy $\partial_x^2\phi=4\pi G(\rho-\rho_0)$ and
$\partial_xp=-\rho\partial_x\phi$. Constant $U$ translates the profiles and the gas
energy equation reduces to $U\partial_xp=-\rho U\partial_x\phi$. The generator uses
exact cell averages of the conserved fields. The regression uses volume-weighted
leaf-cell $L_1$ errors in density, x momentum, potential, x acceleration, and gas
energy. It aligns the potential gauge for periodic runs. [Initializer](../../src/pgen/gravity_slab.cpp),
[regression](../../tst/regression/test_suites/gravity_slab/gravity_slab.py).

| Configuration | Root resolution along x | Check |
|---------------|-------------------------|-------|
| Uniform VL2, RK2, RK3 with packed boundaries | 32, 64, 128 | Spatial convergence |
| VL2 with packed boundaries and static mesh refinement (SMR) | 32, 64, 128 | Convergence across refinement levels |
| Uniform and SMR VL2 with per-block boundaries | 64 | Agreement with packed boundary updates |
| Translating VL2 with adaptive mesh refinement (AMR) | 32, 64 | Convergence and a change in the leaf-block set. Periodic x faces select the per-block Poisson boundary path. |

The 22-case suite also checks units-derived and explicit $4\pi G$, inconsistent unit
input, source assembly after a density floor, and restarting from a checkpoint without
gravity fields. Serial and two-rank CPU runs on the branch with the RHS guard passed.
Potential and acceleration converged at approximately second order for uniform and SMR
cases. The translating AMR case measured orders of 1.72 in potential, 1.90 in acceleration,
and 2.01 in gas energy. The serial and MPI CI jobs collect `convergence.png`.
[CTest registration](../../tst/regression/CMakeLists.txt), [CI workflow](../../.github/workflows/ci.yml).

Serial and two-rank Jeans smoke runs with zero perturbation skipped BiCGSTAB and
produced zero potential. The turbulence smoke run skipped the solver while the
source was zero and used it once density fluctuations developed. Other development
checks exercised a forced one-iteration nonconvergence and Jeans refinement with wide
inactive dimensions. The convergence check stopped the first case with a diagnostic
and the 1D mesh retained its initial eight blocks.

### Jeans dispersion and earlier VL2 convergence

The Jeans regression follows a small sinusoidal density perturbation through the
oscillating and growing regimes of $\omega^2=k^2c_s^2-4\pi G\rho_0$. It measures
frequency or growth rate from total kinetic energy. [Jeans regression](../../tst/regression/test_suites/jeans/jeans.py).

![Jeans dispersion validation](../self_gravity/jeans_dispersion.png)

Before the slab suite, a separate VL2 development check used the stable Jeans wave from
Section 4.2.1 of Mullen, Hanawa & Gammie. The parameters were $\lambda/\lambda_J=1/2$,
$c_s=1/\pi$, $\rho_0=1$, $A=10^{-6}$, $\gamma=5/3$, and $4\pi G=1$. At a quarter period,
$t=\pi/(2\omega)$ with $\omega^2=3$, the linear density reference was
$\rho=\rho_0[1+A(8/15)\sin kx]$. [Mullen, Hanawa & Gammie (2021)](https://doi.org/10.3847/1538-4365/abcfbd).

| $N$ | $L_1(\rho)$ | Order | Modal amplitude error | Order |
|-----|-------------|-------|-----------------------|-------|
| 32  | 1.807e-09 |      | 1.947e-09 |      |
| 64  | 4.354e-10 | 2.05 | 5.242e-10 | 1.89 |
| 128 | 1.002e-10 | 2.12 | 1.325e-10 | 1.98 |
| 256 | 2.289e-11 | 2.13 | 3.306e-11 | 2.00 |
| 512 | 5.421e-12 | 2.08 | 8.233e-12 | 2.01 |

### Bonnor–Ebert comparison

An earlier matched-physics comparison with Athena++ tracked the growth of the peak
density through barotropic stiffening. The peak density increased by more than five
orders of magnitude, and both runs crossed $\rho_{\rm crit}$ at nearly the same time.
Jeans refinement added levels as the first core formed.

![Bonnor–Ebert collapse density evolution](../self_gravity/collapse_be_density_evolution.png)
