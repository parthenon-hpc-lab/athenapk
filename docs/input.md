# Input (parameter) files

## Hydro/MHD

`AthenaPK` currently supports compressible (magneto)hydrodynamic simulations.
Key parameters are controlled via the `<hydro>` block in the input file and include

Parameter: `fluid` (string)
- `euler` for hydrodynamics
- `glmmhd` for MHD using GLM based divergence cleaning

### Common options

#### Riemann solvers

Fluxes are calculated using one of the following (1D) Riemann solvers.

Parameter: `riemann` (string)
- `llf` : Local Lax Friedrichs or Rusanov's method[^LLF].
Most diffusive Riemann solver. Not recommended for applications.
In `AthenaPK` only supported in combination with `dc` reconstruction and mainly
used for first order flux correction.
- `hlle` : Harten-Lax-van-Leer[^HLL83] with using signal speeds as proposed by Einfeldt[^E91]. Very diffusive for contact discontinuities.
- `hllc` : (HD only) Similar to HLLE but captures the _C_ontact discontinuity and is less diffusive, see [^LLF]
- `hlld` : (MHD only) Similar to HLLE but captures more _D_iscontinuities and is less diffusive, see [^MK05]
- `none` : Disable calculation for (M)HD fluxes. Useful, e.g., for testing pure diffusion equations.
Requires `hydro/reconstruction=dc` (though reconstruction is not used in practice).

[^LLF]:
    E.F. Toro, "Riemann Solvers and numerical methods for fluid dynamics", 2nd ed., Springer-Verlag, Berlin, (1999) chpt. 10.

[^HLL83]:
    A. Harten, P. D. Lax and B. van Leer, "On upstream differencing and Godunov-type schemes for hyperbolic conservation laws", SIAM Review 25, 35-61 (1983)

[^E91]:
    Einfeldt et al., "On Godunov-type methods near low densities", JCP, 92, 273 (1991)

[^MK05]:
    Miyoshi, T. and Kusano, K., "A multi-state HLL approximate Riemann solver for ideal magnetohydrodynamics", Journal of Computational Physics, vol. 208, no. 1, pp. 315–344, 2005. doi: https://dx.doi.org/10.1016/j.jcp.2005.02.017

#### Reconstruction
Primitive variables are reconstructed using one of the following methods.

Parameter: `reconstruction` (string)
- `dc` : donor cell/piecewise constant (first order)
- `plm` : piecewise linear (second order)
- `ppm` : piecewise parabolic (third order)
- `limo3` : LimO3 (third order)
- `weno3` : WENO3 (third order)
- `wenoz` : WENO-Z (third order but more accurate than WENO3)

Note, `ppm` and `wenoz` need at least three ghost zones (`parthenon/mesh/num_ghost`).

#### Floors

Three floors can be enforced.
In practice, this happens in the conserved to primitive variable converison.

By default, all floors are disabled (set to a negative value) and the code will crash
with an error message when negative values are encountered.

To control the floors, following parameters can be set in the `<hydro>` block:
- `dfloor` (float): density floor in code units
- `pfloor` (float): pressure floor in code units
- `Tfloor` (float): temperature floor in K (requires a set of units to be defined)

*Note* the pressure floor will take precedence over the temperature floor in the
conserved to primitive conversion if both are defined.

#### Units

See(here)[units.md].

#### Diffusive processes

Diffusive processes in AthenaPK can be configured in the `<diffusion>` block of the input file.
```
<diffusion>
integrator = unsplit       # alternatively: rkl2 (for rkl2 integrator (operator split integrator)
#rkl2_max_dt_ratio = 100.0 # limits the ratio between the parabolic and hyperbolic timesteps (only used for RKL2 operator split integrator)
#cfl = 1.0                 # Additional safety factor applied in the caluclation of the diffusive timestep (used in both unsplit and RKL2 integration schemes). Defaults to hyperbolic cfl.

conduction = anisotropic               # none (disabled), or isotropic, or anisotropic
conduction_coeff = fixed               # alternative: spitzer
thermal_diff_coeff_code = 0.01         # fixed coefficent in code units (code_length^2/code_time)
#spitzer_cond_in_erg_by_s_K_cm = 4.6e7 # spitzer coefficient in cgs units (requires definition of a unit system)
#conduction_sat_phi = 0.3              # fudge factor to account for uncertainties in saturated fluxes


viscosity = none            # none (disabled) or isotropic
viscosity_coeff = fixed
mom_diff_coeff_code = 0.25  # fixed coefficent of the kinetmatic viscosity in code units (code_length^2/code_time)

resistivity = none          # none (disabled) or ohmic
resistivity_coeff = fixed
ohm_diff_coeff_code = 0.25  # fixed coefficent of the magnetic (ohmic) diffusivity code units (code_length^2/code_time)
```
(An)isotropic thermal conduction (with fixed or Spitzer coefficient), and isotropic viscosity and
resistivity with fixed coefficient are currently implemented.
They can be integrated in an unsplit manner or operator split using a second-order accurate RKL2
supertimestepping algorithm.
More details are described in the following.

#### Integrators

Diffusive processes can be integrated in either an unsplit
fashion (`diffusion/integrator=unsplit`) or operator split using a second-order accurate
RKL2 super timestepping algorithm (`diffusion/integrator=rkl2`) following [^M+14].

In the unsplit case, the diffusive processes are included at the end of every stage in
the main integration loop and the global timestep is limited accordingly.
A separate CFL can be set for the diffusive processes via `diffusion/cfl=...`, which
defaults to the hyperbolic value if not set.

In the RKL2 case, the global timestep is not limited by the diffusive processes by default.
However, as reported by [^V+17] a large number of stages
($`s \approx \sqrt(\Delta t_{hyp}/\Delta t_{par}) \geq 20`$) in the supertimestepping
(in combination with anisotropic, limited diffusion) may lead to a loss in accuracy, which
is why the difference between hyperbolic and parabolic timesteps can be limited by
`diffusion/rkl2_max_dt_ratio=...` and a warning is shown if the ratio is above 400.

[^M+14]:
    C. D. Meyer, D. S. Balsara, and T. D. Aslam, “A stabilized Runge–Kutta–Legendre method for explicit super-time-stepping of parabolic and mixed equations,” Journal of Computational Physics, vol. 257, pp. 594–626, 2014, doi: https://doi.org/10.1016/j.jcp.2013.08.021.

[^V+17]:
    B. Vaidya, D. Prasad, A. Mignone, P. Sharma, and L. Rickler, “Scalable explicit implementation of anisotropic diffusion with Runge–Kutta–Legendre super-time stepping,” Monthly Notices of the Royal Astronomical Society, vol. 472, no. 3, pp. 3147–3160, 2017, doi: 10.1093/mnras/stx2176.


##### Isotropic (hydro and MHD) and anisotropic thermal conduction (only MHD)
In the presence of magnetic fields thermal conduction is becoming anisotropic with the flux along
the local magnetic field direction typically being much stronger than the flux perpendicular to the magnetic field.

From a theoretical point of view, thermal conduction is included in the system of MHD equations by an additional
term in the total energy equation:
```math
\delta_t E + \nabla \cdot (... + \mathbf{F}_\mathrm{c})
```
where the full thermal conduction flux $`\mathbf{F}_\mathrm{c}`$ contains both the classic thermal conduction
```math
\mathbf{F}_\mathrm{classic} = - \kappa \mathbf{\hat b} (\mathbf{\hat b \cdot \nabla T})
```
as well as the saturated flux (as introduced by [^CM77])
```math
\mathbf{F}_\mathrm{sat} = - 5 \phi \rho^{-1/2} p^{3/2} \mathrm{sgn}(\mathbf{\hat b \cdot \nabla T}) \mathbf{\hat b}
```

From an implementation point of view, two options implemented and can be configured within a `<diffusion>` block in the input file.
The diffusive fluxes are implemented in an unsplit fashion, i.e., they are added to the hyperbolic fluxes in each stage of
the integration step (before flux correction in case of AMR, and calculating the flux divergence).
Moreover, they are implemented explicitly, i.e., they add a (potentially very restrictive) constraint to the timestep due to the scaling with $`\propto \Delta_x^2`$.
Finally, we employ limiters for calculating the temperature gradients following Sharma & Hammett (2007)[^SH07].
This prevents unphysical conduction against the gradient, which may be introduced because the off-axis gradients are not centered on the interfaces.
Similarly, to account for the different nature of classic and saturated fluxes (parabolic and hyperbolic, respectively),
we follow [^M+12] and use a smooth transition
```math
\mathbf{F}_\mathrm{c} = \frac{q}{q + F_\mathrm{classic}} \mathbf{F}_\mathrm{classic} \quad \mathrm{with} \quad q = 5 \phi \rho^{-1/2} p^{3/2}
```
and upwinding of the hyperbolic, saturated fluxes.

To enable thermal conduction, set

Parameter: `conduction` (string)
- `none` : No thermal conduction
- `isotropic` : Isotropic thermal conduction
- `anisotropic` : Anisotropic thermal conduction

In addition the coefficient (or diffusivity) needs to be set

Parameter: `conduction_coeff` (string)
- `spitzer` : Anisotropic thermal conduction with a temperature dependent classic Spitzer thermal conductivity
  $`\kappa (T) = c_\kappa T^{5/2} \mathrm{erg/s/K/cm}`$ and
  $`c_\kappa`$ being constant prefactor (set via the additional `diffusion/spitzer_cond_in_erg_by_s_K_cm` parameter with a default value of $`4.6\times10^{-7}`$ which assumes a fully ionized hydrogen plasma [^CM77] with $`\ln \lambda = 40`$ approximating ICM conditions). Note, as indicated by the units in the input parameter name, this kind of thermal conductivity requires a full set of units
  to be defined for the simulation.
- `fixed` : Contrary to a temperature dependent conductivity, a simple thermal diffusivity can be used instead for which
the conduction flux is $`\mathbf{F} = - \chi \rho \mathbf{\hat b} (\mathbf{\hat b \cdot \nabla \frac{p_\mathrm{th}}{\rho}})`$
Here, the strength, $`\chi`$, is controlled via the additional `thermal_diff_coeff_code` parameter in code units.
Given the dimensions of $`L^2/T`$ it is referred to a thermal diffusivity rather than thermal conductivity.

Parameter: `conduction_sat_phi` (float)
- Default value 0.3\
Factor to account for the uncertainty in the estimated of saturated fluxes, see [^CM77].
Default value corresponds to the typical value used in literature and goes back to [^MMM80] and [^BM82].


[^SH07]:
    P. Sharma and G. W. Hammett, "Preserving monotonicity in anisotropic diffusion," Journal of Computational Physics, vol. 227, no. 1, Art. no. 1, 2007, doi: https://doi.org/10.1016/j.jcp.2007.07.026.

[^M+12]:
    A. Mignone, C. Zanni, P. Tzeferacos, B. van Straalen, P. Colella, and G. Bodo, “THE PLUTO CODE FOR ADAPTIVE MESH COMPUTATIONS IN ASTROPHYSICAL FLUID DYNAMICS,” The Astrophysical Journal Supplement Series, vol. 198, Art. no. 1, Dec. 2011, doi: https://doi.org/10.1088/0067-0049/198/1/7

[^CM77]:
    L. Cowie and C. F. McKee, “The evaporation of spherical clouds in a hot gas. I. Classical and saturated mass loss rates.,” , vol. 211, pp. 135–146, Jan. 1977, doi: https://doi.org/10.1086/154911

[^MMM80]:
    C. E. Max, C. F. McKee, and W. C. Mead, “A model for laser driven ablative implosions,” The Physics of Fluids, vol. 23, Art. no. 8, 1980, doi: https://doi.org/10.1063/1.863183

[^BM82]:
    S. A. Balbus and C. F. McKee, “The evaporation of spherical clouds in a hot gas. III - Suprathermal evaporation,” , vol. 252, pp. 529–552, Jan. 1982, doi: https://doi.org/10.1086/159581

#### Viscosity/Momentum diffusion

Only isotropic viscosity with a (spatially and temporally) fixed coefficient in code units
(`code_length`^2/`code_time`) is currently implemented.
To enable set (in the `<diffusion>` block)
```
viscosity = isotropic
viscosity_coeff = fixed
mom_diff_coeff_code = 0.25  # fixed coefficent of the kinetmatic viscosity in code units (code_length^2/code_time)
```

#### Resistivity/Ohmic diffusion

Only resistivity with a (spatially and temporally) fixed coefficient in code units
(`code_length`^2/`code_time`)is currently implemented.
To enable set (in the `<diffusion>` block)
```
resistivity = ohmic
resistivity_coeff = fixed
ohm_diff_coeff_code = 0.25  # fixed coefficent of the magnetic (ohmic) diffusivity code units (code_length^2/code_time)
```


### Additional MHD options in `<hydro>` block

Parameter: `glmmhd_source` (string)
- `dedner_plain` (default): Basic Dedner+2002[^D02] source function, i.e., right hand side is only defined for $`\delta_t \psi`$ with $`- (c_h^2/ c_p^2) \psi`$.
- `dedner_extended` :  Extended Dedner+2002[^D02] source function, i.e., additional terms on the right hand side that also modify the momentum and total energy density fields.
This formulation is not conservative any more, however, potentially results in
_"a more robust scheme in presence of strong discontinuity propagating through highly magnetized environment more robus solution"_[^MT10].

Parameter: `glmmhd_alpha` (float)
- Real value between 0 and 1. (default: 0.1)\
Corresponds to the ratio of diffusive, $`T_d`$ to advective $`T_a`$ timescales of the divergence cleaning.
Dedner+2002[^D02] suggested to use a grid independent value of $`c_p^2/c_h=0.18`$ to determine $`c_p`$ in the source term.
However, Mignone & Tzeferacos2010[^MT10] pointed out that this is not a dimensionless quantify.
For this reason, they defined $`\alpha = \Delta_x c_h / c_p^2`$ and update $`\psi`$ numerically with
```math
\psi^{n+1} = \psi^n \mathrm{exp}(- \alpha \Delta_t c_h / \Delta_x),
```
see their equation (27).
This result in a self consistent ratio of timescale: $`\alpha = T_d / T_a`$ with
$`T_d = \Delta_x^2 / c_p^2`$ and $`T_a = \Delta_x / c_h`$.
We implemented this apporoach.
In practice (for the choice of setting the divergence cleaning speed described below), the argument of the exponential reduces to $`-c_{cfl} \alpha`$ if $`\Delta_t`$ is the global timestep constrained by the hyperbolic timestep.
If, for example, the global timestep is further restricted by an explicit diffusive process, then this "shortcut" does not apply.
**Note**, the optimal choice for $`\alpha`$ is a problem dependent.

##### Side note on setting the divergence cleaning speed

The cleaning speed $`c_h`$ at which the divergence errors are transported can be defined locally and globally.
Typically the latter approach is chosen (e.g., [^D02],[^MT10], [^D18]) because of its simplicity: no additional handling of a spatially varying quantity is required.
We follow the same approach in our implementation.


We set the cleaning speed following the original paper by Dedner+2002[^D02] to
```math
c_h = c_{cfl} \mathrm{min}_\Omega (\Delta_{x_1}, \Delta_{x_2}, \Delta_{x_2}) / \Delta_t
```
where $`\mathrm{min}_\Omega`$ corresponds to the minimum cell extent in the entire simulation domain.
This definitions results in the maximum $`c_h`$ that is compatible with the hyperbolic timestep $`\Delta_t`$.
In other words, no new timestep restriction is introduced.

For uniform mesh simulations this $`c_h`$ directly corresponds to the global maxium signal speed
$`\lambda_{\mathrm{max},\Omega} = \mathrm{max}_\Omega (|u_{x_1}| + c_{f,1}, |u_{x_2}| + c_{f,2},|u_{x_3}| + c_{f,3})`$.
For static/adaptive mesh refinement simulations the dependency on the global, minimum cell extent is important
because $`\lambda_\mathrm{max}`$ could be larger on a coarse block than on a fine block so that using the global
$`c_h = \lambda_\mathrm{max}`$ could violate the CFL condition on finer level.

[^D02]:
    A. Dedner, F. Kemm, D. Kröner, C.-D. Munz, T. Schnitzer, and M. Wesenberg, “Hyperbolic Divergence Cleaning for the MHD Equations,” Journal of Computational Physics, vol. 175, no. 2, Art. no. 2, 2002, doi: https://doi.org/10.1006/jcph.2001.6961.

[^MT10]:
    A. Mignone and P. Tzeferacos, “A second-order unsplit Godunov scheme for cell-centered MHD: The CTU-GLM scheme,” Journal of Computational Physics, vol. 229, no. 6, Art. no. 6, 2010, doi: https://doi.org/10.1016/j.jcp.2009.11.026.

[^D18]:
    D. Derigs, A. R. Winters, G. J. Gassner, S. Walch, and M. Bohm, “Ideal GLM-MHD: About the entropy consistent nine-wave magnetic field divergence diminishing ideal magnetohydrodynamics equations,” Journal of Computational Physics, vol. 364, pp. 420–467, 2018, doi: https://doi.org/10.1016/j.jcp.2018.03.002.

### Debugging options

Following options are typically not used for productions runs but can
be useful for debugging and/or testing.

In the `<hydro>` block:

Parameter: `calc_dt_hyp` (bool)
- Enables calculation of the hyperbolic timestep constraint.
Is internally enabled by default if hyperbolic fluxes are calculated (and disabled if
not), but can be overridden by this "external"/input option, which takes precedence
over the internal default.

Parameter: `max_dt` (float)
- Maximum global timestep. Disabled (i.e., set to a negative value) by default.
If set to a positive value, it will limit the `dt` in the simulation if `max_dt` is lower
than any other timestep constraint (e.g., the hyperbolic one).

### Cooling

Tabular cooling (e.g., for optically thin cooling) is enabled through the `cooling` block in the input file.
The tabulated table itself is a text file containing (apart from comments) only two columns (two floating
point numbers per line with the first one being the log10 temperature and the second one the
log10 cooling rate scaled to a source function with $S_{cool} = n_H^2 \Lambda(T)$).

A possible block might look like:

```
<cooling>
enable_cooling = tabular                # To disable, set to `none`
table_filename = schure.cooling_1.0Z    # Path to the cooling table (in a text file)
lambda_units_cgs = 1                    # Conversion factor of the cooling rate relative to CGS units

integrator = townsend              # Other possible options are `rk12` and `rk45` for error bound subcycling
#max_iter = 100                    # Max number of iteration for subcycling. Unsued for Townsend integrator
cfl = 0.1                          # Restrict global timestep to `cfl*e / dedt`, i.e., some fraction of change per cycle in the specific internal energy (i.e., temperature)
d_log_temp_tol = 1e-8              # Tolerance in cooling table between subsequent entries. Both subcycling integrators and cfl restriction rely on a table lookup that assumes equally spaced (in log space) temperature values.
#d_e_tol = 1e-8                    # Tolerance for the relative error in the change of internal energy for the error bound subcyling integrators (rk12 and rk45). Unused for Townsend integrator.
```

*Note* several special cases for handling the lower end of the cooling table/low temperatures:
- Cooling is turned off once the temperature reaches the lower end of the cooling table. Within the cooling function, gas does not cool past the cooling table.
- If the global temperature floor `<hydro/Tfloor>` is higher than the lower end of the cooling table, then the global temperature floor takes precedence.
- The pressure floor if present is not considered in the cooling function, only the temperature floor `<hydro/Tfloor>`

Finally, a more comprehensive descriptions of various conventions used for cooling
functions (and the chosen implementation in AthenaPK) can be found in [Cooling Notes](cooling_notes.md)
and a notebook comparing various cooling tables (and their conversion) in [cooling/cooling.ipynb](cooling/cooling.ipynb).

### Particles

#### Tracers

Tracer particles can be enabled and configured via the `<tracers>` block in the input file.

---

##### Enabling Tracers

```ini
<tracers>
enabled = true
```

---

##### Advection Method

Specify the method for advecting tracers:

```ini
advection_method = vinterp   # options: vinterp (default), montecarlo, ito
```

- `vinterp`: tracers move with the gas velocity interpolated to their position
  (Heun's method). Trajectories are continuous, but the tracer distribution can
  decorrelate from the gas distribution (e.g.
  [Genel et al. 2013](https://doi.org/10.1093/mnras/stt1383)).
- `montecarlo`: tracers jump between neighboring cells with probabilities set by the
  mass fluxes ([Cadiou et al. 2019](https://doi.org/10.1051/0004-6361/201834496)). The tracer
  distribution follows the gas statistically, but trajectories are discontinuous.
- `ito`: the CIC Itô-2 tracers of
  [Moseley et al. 2026](https://doi.org/10.1093/mnras/stag1536), ported from RAMSES.
  Each step, a tracer moves by the mean displacement of a Monte Carlo jump plus a
  uniform random kick with the variance of that jump, both linearly interpolated
  to its position. Trajectories are continuous and the gas distribution is followed
  about as well as with `montecarlo`. With `ito_order = 3` (default 2), the kick also
  matches the jump's skewness (the paper's Itô-3, piecewise skew uniform kick); this
  adds `ndim` moment fields to the exchange.

`montecarlo` and `ito` work with the `rk1`, `rk2`, `rk3` and `vl2` integrators: they
use the mass each face exchanged over the whole step, i.e. the stage fluxes combined as
in the conserved update (see `AccumulateMassFluxes` in `tracers.cpp`).
`montecarlo` does not support adaptive mesh refinement yet; `ito` runs with it but
has not been tested with it.

`ito` adds one ghost-cell exchange per step for its `2 * ndim` moment fields,
separate from the hydro exchanges. At physical boundaries these fields are always
extrapolated with zero gradient, whatever the hydro boundary condition.
Like the Monte Carlo draws, the random kicks are keyed on the tracer, so they do not
depend on the domain decomposition.

The randomness of `montecarlo` is reproducible across backends and restarts: each draw
(stay or hop, through which face, which child cell after entering a finer level) is a
hash of the population's seed and index, the tracer's ID, the cycle number and the
kind of draw (`TracerRoll` in `custom_rng.hpp`). No generator state is kept, so it does
not matter which block, rank or thread handles a tracer, and since the IDs and the
cycle count are restored on restart, a restarted run draws the same numbers as an
uninterrupted one.

With `vinterp` and `ito`, density, pressure, velocity, magnetic field, and the
optional passive-scalar fraction are linearly interpolated to each tracer's
position. For `vinterp`, the stored velocity is also used in the next tracer
integration step.
With `montecarlo`, these quantities are sampled at the host-cell center.

Derivative diagnostics (pressure gradients, divergence, vorticity, magnetic curl,
magnetic tension, and the gradient of magnetic-field strength squared) are central
differences at cell centers, sampled according to

```ini
derivatives_at = cell   # options: cell (default), particle
```

With `cell`, they are taken at the host-cell center for all methods, so their values
can jump when a tracer crosses a cell boundary; magnetic tension then uses the
host-cell magnetic field and its cell-centered derivatives. With `particle`, each
diagnostic is computed at the cell centers around the tracer and linearly
interpolated to its position, with the same weights as the primitive variables (the
vorticity is interpolated as a vector before taking its magnitude). This needs no
extra communication: it uses the second ghost layer, which every reconstruction
already requires. For `montecarlo`, whose tracers sit at cell centers, both options
give the same values.

---

##### Swarm Populations

Multiple tracer populations (swarms) can be defined and configured independently:

```ini
swarm_names = tracers0,tracers1 # examples, any name could work
```

Each swarm's parameters must be provided **within** the `<tracers>` section.

If `swarm_names` is not set, there is a single population named `tracers`, so input
files written before populations were introduced keep working.

###### Example:

```ini
# tracers0: persistent population of tracers injected initially
tracers0_initial_num_tracers_per_cell = 1.0
tracers0_injection_enabled    = false
tracers0_removal_enabled      = false

# tracers1: dynamically injected tracers
tracers1_initial_num_tracers_per_cell = 0
tracers1_injection_enabled    = true
tracers1_injection_criterion  = density_above
tracers1_injection_threshold  = 8.0 # in code units
tracers1_injection_timescale  = 0.05
tracers1_injection_num_target = 1

tracers1_removal_enabled             = true
tracers1_removal_exception           = true
tracers1_removal_exception_criterion = density_above
tracers1_removal_exception_threshold = 8.0 # in code units
tracers1_lifetime                    = 0.05
```

###### Parameters

All parameters below are prefixed with the population's name, `SWARM_NAME_`:

| Parameter | Default | Description |
| --- | --- | --- |
| `initial_num_tracers_per_cell` | `tracers/initial_num_tracers_per_cell`, or 0 if unset | Number of tracers per cell seeded by `initial_seed_method = random_per_block`. |
| `initial_rng_seed` | `tracers/initial_rng_seed`, or 0 if unset | Seed of the population's random draws, see [Initial Seeding](#initial-seeding). |
| `reference_level` | -1 (disabled) | Refinement level, relative to the root grid, for which the per-cell seeding and injection numbers are given. They are scaled by $`2^{n_\mathrm{dim}(\ell_\mathrm{ref} - \ell)}`$ in a block at level $`\ell`$, so the number of tracers per unit volume does not depend on the level. |
| `injection_enabled` | `false` | Inject tracers during the run. Not supported with `parthenon/mesh/refinement = adaptive`. |
| `injection_criterion` | required | Cells eligible for injection: `density_above`, `density_below`, `temperature_above`, `temperature_below`, or `jet` (the AGN jet region; only the `cluster` problem generator provides its geometry, otherwise no cell is eligible). |
| `injection_threshold` | -1 | Threshold of the density (code units) or temperature (K) criteria. The comparison is strict, so a cell exactly at the threshold is not eligible. Not used by `jet`. |
| `injection_num_target` | required, > 0 | Target number of tracers injected per eligible cell over `injection_timescale`. |
| `injection_timescale` | required, > 0 | Each timestep, an eligible cell receives one tracer with probability `injection_num_target / injection_timescale * dt` (including the `reference_level` scaling, and capped at 1). |
| `removal_enabled` | `false` | Remove tracers once they reach `lifetime`. |
| `lifetime` | -1 (never removed) | Time after injection (or seeding) at which a tracer is removed. Code units. |
| `removal_exception` | `false` | Keep tracers reaching their `lifetime` in cells fulfilling `removal_exception_criterion`. The criterion is then checked again at every step, and the tracer is removed at the first step it fails. |
| `removal_exception_criterion` | required with `removal_exception` | As `injection_criterion`, but without `jet`. |
| `removal_exception_threshold` | -1 | As `injection_threshold`. |
| `fields` | empty | Additional fields of the population, see [Per-swarm fields](#per-swarm-fields). |

The temperature criteria require a `units` block and `hydro/He_mass_fraction`.

Note that to keep the population of dynamically injected tracers roughly stable in time, it is recommended to match `injection_timescale` and `lifetime`. If `lifetime` is much larger than the injection timescale (or if removal isn't even enabled), the particle's population can grow increasingly large in an uncontrolled fashion.

---

##### Per-swarm fields

Every swarm always contains the position and ID fields managed by Parthenon plus
the primitive variables: `rho`, `pressure`, `vel_x`, `vel_y`, and `vel_z`.
MHD runs also contain `B_x`, `B_y`, and `B_z`.

Additional fields are selected independently for each swarm with
`SWARM_NAME_fields` in the `<tracers>` block. The default is an empty list. For
example:

```ini
swarm_names = tracers0,tracers1
tracers0_fields = level, div_v, rot_v
tracers1_fields = injection_time, grad_pressure_x, grad_pressure_y
```

This registry controls which fields exist on each swarm. Selecting fields for a
non-restart output remains a separate step in that output block, as described
under [Output Configuration](#output-configuration).

The available fields are:

| Field | Value stored on the tracer |
| --- | --- |
| `injection_time` | Simulation time at which the tracer was created, including tracers created during initial seeding. |
| `lifetime` | Removal lifetime assigned to the tracer. This field requires `SWARM_NAME_removal_enabled=true`. |
| `level` | Refinement level of the tracer's current mesh block. |
| `grad_pressure_x`, `grad_pressure_y`, `grad_pressure_z` | Components of the pressure gradient, calculated with centered differences of the cell-centered pressure. The z component is zero in 2D. |
| `div_v` | Velocity divergence, $`\nabla\!\cdot\!\boldsymbol{v}`$, calculated with centered differences. |
| `rot_v` | Magnitude of the velocity curl, $`\lvert\nabla\!\times\!\boldsymbol{v}\rvert`$. In 2D this is the absolute value of its z component. |
| `rot_B_x`, `rot_B_y`, `rot_B_z` | Components of $`\nabla\!\times\!\boldsymbol{B}`$, calculated with centered differences. These fields require `hydro/fluid=glmmhd`. |
| `tens_B_x`, `tens_B_y`, `tens_B_z` | Components of the magnetic-tension term $`(\boldsymbol{B}\!\cdot\!\nabla)\boldsymbol{B}`$. These fields require `hydro/fluid=glmmhd`. |
| `grad_B2_x`, `grad_B2_y`, `grad_B2_z` | Components of $`\nabla(B^2)`$, calculated with centered differences. These fields require `hydro/fluid=glmmhd`. |
| `scalar_fraction` | The first passive scalar's primitive value (mass fraction). This field requires `hydro/nscalars=1`. |

`level` is added automatically when Monte Carlo advection is used on a multilevel
mesh, including meshes with static or adaptive refinement. That combination needs
the previous refinement level when recentering tracers after communication.
Enabling lifetime-based removal automatically adds `injection_time` and `lifetime`.
These automatically added fields become part of that swarm's effective field
registry.

Unknown or duplicate field names, fields incompatible with the selected fluid,
and `scalar_fraction` without exactly one passive scalar cause an error during
startup. Optional fluid-derived fields are updated by the hydro driver every
full timestep (not just before writing an output), so an output simply
reflects the values as of the last completed step.

---

##### Initial Seeding

```ini
initial_seed_method = random_per_block   # alternatives: user, none (default)
```

This is a global option, i.e. it applies to all populations.
Three seeding methods are supported:

- **`none`** (default)
  - No initial tracers, e.g. when tracers are only injected during the run.

- **`random_per_block`**
  - Seeds particles randomly in each mesh block.
  - **Note**: the random number generator seed uses the unique block id. Therefore, simulations with the mesh decomposition (mesh and meshblock sizes) are identical independent of the number of MPI ranks used, but if the meshblock size is changed for given mesh (and thus the total number of blocks) the initial state will be different.
  - Controlled by:
    - `SWARM_NAME_initial_num_tracers_per_cell`
    - Optional: `SWARM_NAME_initial_rng_seed`, used as seed in addition to the block id. A global `initial_rng_seed` sets the default for all populations, and each population with its own `SWARM_NAME_initial_rng_seed` overrides it. It defaults to 0 otherwise.

- **`user`**
  - Uses the `ProblemSeedInitialTracers` callback to seed particles manually.
  - See [callback documentation](user_pgen.md#initial-tracer-seeding)

Seeding, and the reservation of each block's range of tracer IDs, runs once per
simulation: a restart keeps the restored tracers and ID counters, whatever the method.
Enabling tracers when restarting a run that had them disabled seeds them at the
restart time. Restart files written before populations were introduced keep their
tracers, as long as these are in a population named `tracers`.
When restarting, `swarm_names` must list the same populations in the same order as in
the restart file, otherwise the run stops with an error.

---

##### Output Configuration

By default, swarm fields are written only to restart files.
If they are required for "standard" output files (like single precision `hdf5`),
they need to be added manually to the output block, e.g., (`swarms` and the `*_variables` lines)

```ini
<parthenon/output2>
file_type  = hdf5       # Binary data dump
variables  = prim       # variables to be output
dt         = 0.1        # time increment between outputs
id         = prim
single_precision_output = true

swarms = tracers0,tracers1
tracers0_variables = id, x, y, z, rho
tracers1_variables = id, x, y, z, rho
# write_swarm_xdmf = true   # optional: enables xdmf file for Paraview/Visit
```

Each swarm listed in `swarms` needs its own `SWARM_NAME_variables` key (not
`tracers_variables`, unless a swarm happens to be named `tracers`). The
swarm-agnostic `swarm_variables` applies the same list to every listed swarm
instead, but is only unambiguous with a single swarm; Parthenon warns (and
still applies it to all of them) if there is more than one.

Tracers can be read/processed by Paraview or Visit (via the xdmf file)
or by the `phdf` package shipped with the Parthenon submodule.
A sample plotting script for the latter might look like

```python
import matplotlib.pyplot as plt
import numpy as np
import sys
sys.path.insert(
    1,
    "/path/to/athenapk/external/parthenon"
    + "/scripts/python/packages/parthenon_tools/parthenon_tools",
)

try:
    import phdf
except ModuleNotFoundError:
    print("Couldn't find module to read Parthenon hdf5 files.")

data = phdf.phdf("../run-turbulence/parthenon.prim.00010.phdf")
tracers = data.GetSwarm("tracers")
xs = tracers.x
ys = tracers.y
zs = tracers.z
ids = tracers.id

fig = plt.figure()
ax = fig.add_subplot(projection='3d')

ax.scatter(xs, ys, zs,s=1,c=ids)
```
resulting in the following image:

![image](img/tracer_example.png)

Following restrictions apply to the current tracer implementation:
- The `scalar_fraction` field supports exactly one passive scalar.
- The `turbulence` problem generator's tracer density history does not support dynamic
  injection in the first population (the one it tracks).
- Only `parthenon/mesh/packs_per_rank=1` (the default) is currently supported.
- Tracers require a double-precision build (no `PARTHENON_SINGLE_PRECISION`); see
  the `EncodeOffset`/`DecodeOffset` comment in `particles_utils.hpp` for why.

Please get in touch, if you interested in running simulations that require lifting one (or more) of those restrictions.

## Gravity

A general spherically symmetric gravitational field (NFW dark matter halo, BCG,
and/or point-mass SMBH) is implemented as `gravity::SphericalGravity` in
`src/gravity/spherical_gravity.hpp`. It is not specific to any one problem
generator: it parses its parameters from a caller-supplied input block and
exposes inlined `g_from_r`/`rho_from_r` kernels for use as a source term or in
setting up initial conditions.

Currently the `cluster` problem generator is the only consumer, wiring it up to
the `<problem/cluster/gravity>` block via `ClusterGravity`. See [Galaxy Cluster
and Cluster-like Problem Setup](cluster.md#fixed-gravitational-profile) for the
full parameter list and the underlying physics.

## Boundary conditions

In addition to enrolling custom boundary conditions, three general options are currently supported by default:

- `periodic`: Work without restrictions (implemented in upstream Parthenon)
- `outflow`: Last layer of active cells is copied into ghost cells. Work (technicaly) without restrictions (implemented in upstream Parthenon). Physically care must be taken when using outflow conditions in subsonic flows (as characteristics can travel into the domain, which is not properly handled by copying the active cell data).
It is recommended to implement custom, problem specific boundary conditions for subsonic outflows, see large body of engineering literature.
For supersonic outflows there is no issue as the flow itself is faster than the fastest characteristic.
- `reflecting`: Work only for cell-centered *hydro* fluid variables
(implemented in AthenaPK currently without support for particles or `Metadata::Fine` fields,
 where the latter are currently not being used in AthenaPK).
 Note, that we specifically do *not* provide "reflecting" boundary conditions for the magnetic
 fields as these kind of configurations are typically highly problem dependent and, thus,
 require manual treatment.

They are being used by specifying the name as parameter value for the
`ix1_bc`, `ox1_bc`, `ix2_bc`, `ox2_bc`, `ix3_bc`, and `ox3_bc` paraemters
in the `<parthenon/mesh>` block of the input file for the inner and outer
(say left and right in x1 direction) in each coordinate direction, respectively.
