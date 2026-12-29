# Inventory of `src`

All 95 tracked files in `src` (22344 lines) at commit 86bb9519. All were reviewed file by file. "Issues" links to the
findings located in the file; 51 files have none. Issues that are only located in inputs, docs or tests:
[052](issues/052-docs-and-inputs-mismatch.md), [055](issues/055-my-cluster-input-outdated.md), [076](issues/076-cluster-ito-tracers-test-tolerance.md), [096](issues/096-shattering-input-absolute-path.md).
See [OVERVIEW.md](OVERVIEW.md) for the list of issues and [the review notes](#review-notes) for what was checked and dismissed.

## Core

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/CMakeLists.txt` | 40 | Source list of the executable | - | none |
| `src/main.cpp` | 185 | Program entry: registers the callbacks of the selected problem generator, runs the driver | `main` | [081](issues/081-user-seed-without-callback.md), [093](issues/093-rand-blast-hello-world.md) |
| `src/main.hpp` | 57 | Enums (fluid, solvers, reconstruction, diffusion, ...) and indices of the variables | enums, `IDN` ... `IPS` | none |
| `src/units.hpp` | 135 | Code units and physical constants (CGS) | `Units` | none |
| `src/bvals/boundary_conditions_apk.hpp` | 90 | Reflecting boundary conditions for the hydro variables | `ReflectBC` | none |

## Equation of state

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/eos/eos.hpp` | 63 | Abstract base class | `EquationOfState` | none |
| `src/eos/adiabatic_hydro.hpp` | 154 | Ideal gas for hydro: cell-wise conversion, floors and ceilings, sound speed | `AdiabaticHydroEOS::ConsToPrim` | none |
| `src/eos/adiabatic_hydro.cpp` | 55 | Conversion for all blocks | `ConservedToPrimitive` | none |
| `src/eos/adiabatic_glmmhd.hpp` | 179 | Ideal gas for GLM-MHD: cell-wise conversion, fast magnetosonic speed | `AdiabaticGLMMHDEOS::ConsToPrim` | none |
| `src/eos/adiabatic_glmmhd.cpp` | 56 | Conversion for all blocks | `ConservedToPrimitive` | none |

## Hydro package and driver

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/hydro/hydro.hpp` | 80 | Declarations, callback types, table of flux functions | `FluxFunKey_t`, `GetNVars` | none |
| `src/hydro/hydro.cpp` | 1404 | Hydro package: input parameters, history, timestep, sources, fluxes, first-order flux correction | `Initialize`, `EstimateTimestep`, `CalculateFluxes`, `CalculateFluxesTight`, `FirstOrderFluxCorrect`, `AddUnsplitSources`, `AddSplitSources*` | [001](issues/001-fofc-block-boundary-conservation.md), [005](issues/005-llf-ignores-unsplit-diffusion.md), [013](issues/013-diffusion-without-integrator-ignored.md), [014](issues/014-llf-tight-loop-out-of-bounds.md), [015](issues/015-mhd-only-diffusion-with-euler.md), [016](issues/016-reldivb-history-1d-2d.md), [018](issues/018-strang-source-full-dt.md), [051](issues/051-calc-dt-hyp-false-with-mhd.md), [053](issues/053-fofc-vl2-primitives.md), [054](issues/054-inconsistent-mean-molecular-mass.md), [057](issues/057-unknown-refinement-type-ignored.md), [058](issues/058-unsupported-solver-combination-message.md) |
| `src/hydro/hydro_driver.hpp` | 32 | Driver class | `HydroDriver` | none |
| `src/hydro/hydro_driver.cpp` | 744 | Task lists: RK/VL2 stages, RKL2 super-time-stepping, gravity, tracers, AGN triggering | `MakeTaskCollection`, `AddSTSTasks`, `RKL2StepFirst`, `RKL2StepOther` | [001](issues/001-fofc-block-boundary-conservation.md), [024](issues/024-stellar_feedback_stale_prims.md), [053](issues/053-fofc-vl2-primitives.md), [072](issues/072-tower-power-rk-overinjection.md) |
| `src/hydro/glmmhd/glmmhd.hpp` | 26 | Declaration of the divergence cleaning source | `DednerSource` | none |
| `src/hydro/glmmhd/dedner_source.cpp` | 79 | Divergence cleaning source terms (plain and extended) | `DednerSource` | [012](issues/012-dedner-extended-1d-out-of-bounds.md) |
| `src/hydro/prolongation/custom_ops.hpp` | 190 | Min-mod prolongation with limited total variation | `ProlongateCellMinModMultiD` | [056](issues/056-prolongation-wrong-output-argument.md) |

## Diffusion

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/hydro/diffusion/diffusion.hpp` | 173 | Limiters and diffusivity classes | `ThermalDiffusivity`, `MomentumDiffusivity`, `OhmicDiffusivity` | none |
| `src/hydro/diffusion/diffusion.cpp` | 53 | Calls the enabled diffusive fluxes | `CalcDiffFluxes` | none |
| `src/hydro/diffusion/conduction.cpp` | 549 | Isotropic/anisotropic, fixed/Spitzer thermal conduction with saturation, timestep | `ThermalFluxIsoFixed`, `ThermalFluxGeneral`, `EstimateConductionTimestep` | [003](issues/003-aniso-conduction-2d-ignores-bz.md), [004](issues/004-conduction-general-1d-out-of-bounds.md) |
| `src/hydro/diffusion/viscosity.cpp` | 294 | Isotropic viscosity, timestep | `MomentumDiffFluxIsoFixed`, `EstimateViscosityTimestep` | none |
| `src/hydro/diffusion/resistivity.cpp` | 240 | Ohmic resistivity, timestep | `OhmicDiffFluxIsoFixed`, `EstimateResistivityTimestep` | none |

## Riemann solvers

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/hydro/rsolvers/rsolvers.hpp` | 65 | Template declaration, no-op solvers, includes | `Riemann<..., none>` | none |
| `src/hydro/rsolvers/hydro_hlle.hpp` | 140 | HLLE for hydro | `Riemann<euler, hlle>` | none |
| `src/hydro/rsolvers/hydro_hllc.hpp` | 159 | HLLC for hydro | `Riemann<euler, hllc>` | none |
| `src/hydro/rsolvers/hydro_dc_llf.hpp` | 144 | LLF for hydro with donor cell states, also used by the first-order flux correction | `Riemann<euler, llf>` | none |
| `src/hydro/rsolvers/glmmhd_hlle.hpp` | 191 | HLLE for GLM-MHD | `Riemann<glmmhd, hlle>` | none |
| `src/hydro/rsolvers/glmmhd_hlld.hpp` | 390 | HLLD for GLM-MHD | `Riemann<glmmhd, hlld>` | none |
| `src/hydro/rsolvers/glmmhd_dc_llf.hpp` | 181 | LLF for GLM-MHD with donor cell states, also used by the first-order flux correction | `Riemann<glmmhd, llf>` | none |

## Reconstruction

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/recon/dc_simple.hpp` | 49 | Donor cell (constant) | `Reconstruct<dc, ...>` | none |
| `src/recon/plm_simple.hpp` | 72 | Piecewise linear | `PLM` | none |
| `src/recon/ppm_simple.hpp` | 200 | Piecewise parabolic | `PPM` | none |
| `src/recon/limo3_simple.hpp` | 123 | LimO3 | `LimO3`, `limo3_limiter` | none |
| `src/recon/weno3_simple.hpp` | 103 | WENO3 | `WENO3` | none |
| `src/recon/wenoz_simple.hpp` | 119 | WENO-Z | `WENOZ` | none |

## Source terms and utilities

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/hydro/srcterms/gravitational_field.hpp` | 68 | Static gravitational field | `GravitationalFieldSrcTerm` | none |
| `src/hydro/srcterms/tabular_cooling.hpp` | 249 | Cooling table lookup, embedded RK steppers | `CoolingTableObj`, `RK12Stepper`, `RK45Stepper`, `TabularCooling` | [021](issues/021-cooling_optimal_step_exponent.md), [059](issues/059-cooling_table_upper_end_out_of_bounds.md), [064](issues/064-townsend_above_table_slope.md) |
| `src/hydro/srcterms/tabular_cooling.cpp` | 729 | Table input, subcycling and Townsend integration, timestep | `SrcTerm`, `SubcyclingFixedIntSrcTerm`, `TownsendSrcTerm`, `EstimateTimeStep` | [020](issues/020-cooling_lambda_units_inverted.md), [025](issues/025-townsend_unit_slope.md), [060](issues/060-cooling_time_output_uneven_table.md), [064](issues/064-townsend_above_table_slope.md) |
| `src/utils/few_modes_ft.hpp` | 71 | Declaration of the few-modes Fourier transform | `FewModesFT` | none |
| `src/utils/few_modes_ft.cpp` | 455 | Stochastic process in spectral space and explicit inverse transform | `Generate`, `SetPhases`, `MakeRandomModes` | [029](issues/029-fmft-phase-shift-refined-levels.md), [030](issues/030-fmft-random-modes-zero-mode.md) |

## Self-gravity

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/self_gravity/poisson_equation.hpp` | 367 | Discrete Poisson operator for the Parthenon solvers | `PoissonEquation` | none |
| `src/self_gravity/self_gravity.hpp` | 90 | Declarations | `EnergyWork` | none |
| `src/self_gravity/self_gravity.cpp` | 518 | Package setup, right-hand side, momentum and energy source | `Initialize`, `FillPoissonRHS`, `ApplyGravityMomentum`, `ApplyGravityEnergy` | [038](issues/038-relative-tolerance-warm-start.md), [039](issues/039-uniform-density-swindle-aborts.md) |
| `src/self_gravity/self_gravity_driver.cpp` | 185 | Tasks for the Poisson solve | `SolvePoisson`, `AddSolvePoissonTasks`, `AddStepStartTasks` | [038](issues/038-relative-tolerance-warm-start.md), [039](issues/039-uniform-density-swindle-aborts.md), [077](issues/077-grav-phi-zero-in-initial-output.md) |

## Refinement criteria

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/refinement/refinement.hpp` | 29 | Declarations | - | none |
| `src/refinement/gradient.cpp` | 94 | Pressure and velocity gradient | `PressureGradient`, `VelocityGradient` | [078](issues/078-pressure-gradient-1d-noop.md), [082](issues/082-velocity-gradient-1d-out-of-bounds.md) |
| `src/refinement/jeans.cpp` | 93 | Cells per Jeans length | `Jeans` | none |
| `src/refinement/other.cpp` | 44 | Maximum density, always refine | `MaxDensity` | [036](issues/036-maxdensity-reads-ghost-cell.md) |

## Tracer particles

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/particles/custom_rng.hpp` | 106 | Hash based, reproducible random numbers | `hash`, `SeedFromIndices` | [034](issues/034-injection-seed-time-units.md) |
| `src/particles/particles_utils.hpp` | 181 | Criteria and helpers for injection and removal | `ParticlesCriterion`, `CalculateRefinementScale` | [079](issues/079-reference-level-1d-scaling.md) |
| `src/particles/particles_utils.cpp` | 408 | Injection and removal of particles | `InjectParticles`, `RemoveParticles` | [034](issues/034-injection-seed-time-units.md) |
| `src/particles/tracers/tracers.hpp` | 183 | Types, derivatives of cell data, declarations | `AddCellDerivatives`, `AdvectMethod` | [080](issues/080-tracer-derivatives-1d-out-of-bounds.md) |
| `src/particles/tracers/tracers.cpp` | 1538 | Tracer package: seeding, mass fluxes, advection (interpolation, Monte Carlo, Ito), sampling | `Initialize`, `SeedInitialTracers`, `AccumulateMassFluxes`, `ComputeItoMoments`, `AdvectTracers`, `CenterTracers`, `FillTracers` | [033](issues/033-initial-seeding-rng-pool.md), [035](issues/035-ito-tracers-leak-through-reflecting-walls.md), [037](issues/037-montecarlo-coarse-fine-second-layer.md), [081](issues/081-user-seed-without-callback.md) |

## Problem generators

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/pgen/CMakeLists.txt` | 32 | Source list | - | none |
| `src/pgen/pgen.hpp` | 174 | Declarations of all callbacks | - | none |
| `src/pgen/advection.cpp` | 125 | Advected overdensity | `ProblemGenerator`, `InitUserMeshData` | [083](issues/083-advection-period.md) |
| `src/pgen/blast.cpp` | 209 | Blast wave, optionally with a density map from an image | `ProblemGenerator`, `InitUserMeshData` | [040](issues/040-blast-image-out-of-bounds.md), [084](issues/084-blast-pbm-row-padding.md), [089](issues/089-gamma-default-integer-division.md) |
| `src/pgen/cloud.cpp` | 276 | Cloud in wind | `ProblemGenerator`, `InflowWindX2`, `ProblemCheckRefinementBlock` | [011](issues/011-shattering-restart-loses-rescaled-times.md), [041](issues/041-cloud-oblique-field-is-transverse.md), [042](issues/042-cloud-user-refinement-no-scalars.md), [085](issues/085-cloud-refinement-off-by-one.md), [086](issues/086-cloud-rescale-requires-output-dt.md) |
| `src/pgen/collapse_be.cpp` | 303 | Collapse of a Bonnor-Ebert sphere | `ProblemGenerator`, `ApplyBarotropicCooling`, `MaskPoissonSource` | none |
| `src/pgen/cpaw.cpp` | 346 | Circularly polarized Alfven wave with error output | `ProblemGenerator`, `UserWorkAfterLoop` | [043](issues/043-cpaw-error-not-mpi-reduced.md), [046](issues/046-linear-wave-2d-default-angle.md), [048](issues/048-mhd-pgens-no-fluid-check.md), [049](issues/049-mhd-wave-pgens-1d-2d-heap-corruption.md), [087](issues/087-cpaw-error-not-volume-weighted.md) |
| `src/pgen/diffusion.cpp` | 160 | Diffusion tests (step, ring, Gaussian) | `ProblemGenerator` | [048](issues/048-mhd-pgens-no-fluid-check.md) |
| `src/pgen/field_loop.cpp` | 328 | Field loop advection | `ProblemGenerator`, `ProblemInitPackageData` | [044](issues/044-field-loop-reldivb-2d-length.md), [045](issues/045-field-loop-restart-inf-divb.md), [048](issues/048-mhd-pgens-no-fluid-check.md), [088](issues/088-field-loop-density-loop.md) |
| `src/pgen/gravity_slab.cpp` | 68 | Self-gravitating slab | `ProblemGenerator` | none |
| `src/pgen/jeans.cpp` | 89 | Jeans instability | `ProblemGenerator` | none |
| `src/pgen/kh.cpp` | 260 | Kelvin-Helmholtz instability | `ProblemGenerator` | [090](issues/090-kh-iprob1-not-implemented.md) |
| `src/pgen/linear_wave.cpp` | 519 | Linear hydro waves with error output | `InitUserMeshData`, `ProblemGenerator`, `UserWorkAfterLoop` | [046](issues/046-linear-wave-2d-default-angle.md), [091](issues/091-linear-wave-error-file-nx3.md), [092](issues/092-linear-wave-flag-unchecked.md) |
| `src/pgen/linear_wave_mhd.cpp` | 746 | Linear MHD waves with error output | `InitUserMeshData`, `ProblemGenerator`, `UserWorkAfterLoop` | [046](issues/046-linear-wave-2d-default-angle.md), [048](issues/048-mhd-pgens-no-fluid-check.md), [049](issues/049-mhd-wave-pgens-1d-2d-heap-corruption.md), [092](issues/092-linear-wave-flag-unchecked.md) |
| `src/pgen/lw_implode.cpp` | 77 | Liska & Wendroff implosion | `ProblemGenerator` | [047](issues/047-lw-implode-y0-per-block.md) |
| `src/pgen/orszag_tang.cpp` | 64 | Orszag-Tang vortex | `ProblemGenerator` | [048](issues/048-mhd-pgens-no-fluid-check.md) |
| `src/pgen/rand_blast.cpp` | 150 | Random blast waves | `ProblemGenerator`, `RandomBlasts` | [048](issues/048-mhd-pgens-no-fluid-check.md), [089](issues/089-gamma-default-integer-division.md), [093](issues/093-rand-blast-hello-world.md), [094](issues/094-rand-blast-skips-blasts.md) |
| `src/pgen/shattering.cpp` | 251 | Shattering of multiple clouds | `InitUserMeshData`, `ProblemGenerator` | [011](issues/011-shattering-restart-loses-rescaled-times.md), [050](issues/050-shattering-noise-identical-per-block.md), [086](issues/086-cloud-rescale-requires-output-dt.md), [095](issues/095-shattering-box-origin-unchecked.md) |
| `src/pgen/sod.cpp` | 52 | Shock tube | `ProblemGenerator` | none |
| `src/pgen/turbulence.cpp` | 1100 | Driven turbulence with restartable forcing | `ProblemInitPackageData`, `ProblemGenerator`, `Driving` | [002](issues/002-turbulence-second-restart-state.md), [032](issues/032-turb-hst-temperature-stale.md), [073](issues/073-turb-b0-zero-nan-field.md), [074](issues/074-turb-correlations-header-split.md), [075](issues/075-turb-no-forcing-power-nan.md) |

## Galaxy cluster

| File | Lines | Purpose | Main entry points | Issues |
|---|---:|---|---|---|
| `src/pgen/cluster.cpp` | 949 | Cluster problem generator: setup, source terms, derived output | `ProblemInitPackageData`, `ProblemGenerator`, `UserWorkBeforeOutput` | [008](issues/008-dipole_potential_z_component.md), [060](issues/060-cooling_time_output_uneven_table.md), [061](issues/061-gravity_srcterm_no_default.md), [062](issues/062-history_counters_multiple_outputs.md) |
| `src/pgen/cluster/agn_feedback.hpp` | 69 | Declaration | `AGNFeedback` | none |
| `src/pgen/cluster/agn_feedback.cpp` | 418 | Thermal, kinetic and magnetic AGN feedback | `FeedbackSrcTerm`, `GetFeedbackPower`, `GetFeedbackMassRate` | [027](issues/027-agn-jet-velocity-check-absolute-tolerance.md), [028](issues/028-agn-triggered-jet-temperature-offset.md), [066](issues/066-agn-feedback-ceilings-use-stale-prim.md) |
| `src/pgen/cluster/agn_triggering.hpp` | 131 | Declaration, triggering modes | `AGNTriggering` | none |
| `src/pgen/cluster/agn_triggering.cpp` | 587 | Accretion rates (cold gas, Bondi, Booth-Schaye), removal of accreted gas | `GetAccretionRate`, `ReduceColdMass`, `ReduceBondiTriggeringQuantities`, `RemoveBondiAccretedGas` | [026](issues/026-agn-accretion-keeps-passive-scalars.md), [054](issues/054-inconsistent-mean-molecular-mass.md), [065](issues/065-agn-bondi-nan-zero-mass.md), [067](issues/067-agn-triggering-file-duplicate-lines.md), [068](issues/068-agn-triggering-params-not-validated.md), [070](issues/070-docs-cluster-agn-mismatches.md) |
| `src/pgen/cluster/cluster_clips.hpp` | 25 | Declaration | `ApplyClusterClips` | none |
| `src/pgen/cluster/cluster_clips.cpp` | 174 | Floors and ceilings within a radius | `ApplyClusterClips` | [006](issues/006-clips_alfven_ceiling_density_sqrt.md), [007](issues/007-clips_stale_velocity_after_density_raise.md) |
| `src/pgen/cluster/cluster_gravity.hpp` | 237 | NFW, Hernquist and point mass gravity | `ClusterGravity` | [009](issues/009-snia_uninitialized_bcg_density.md) |
| `src/pgen/cluster/cluster_reductions.hpp` | 24 | Declarations | - | none |
| `src/pgen/cluster/cluster_reductions.cpp` | 99 | History reductions | `LocalReduceColdGas`, `LocalReduceAGNExtent` | [019](issues/019-agn_extent_not_a_maximum.md) |
| `src/pgen/cluster/cluster_utils.hpp` | 56 | Change of density at fixed velocity (and temperature) | `AddDensityToConsAtFixedVel`, `AddDensityToConsAtFixedVelTemp` | [026](issues/026-agn-accretion-keeps-passive-scalars.md), [070](issues/070-docs-cluster-agn-mismatches.md) |
| `src/pgen/cluster/entropy_profiles.hpp` | 45 | ACCEPT entropy profile | `ACCEPTEntropyProfile` | none |
| `src/pgen/cluster/hydrostatic_equilibrium_sphere.hpp` | 202 | Declarations and P-K-rho relations | `HydrostaticEquilibriumSphere`, `PRhoProfile` | none |
| `src/pgen/cluster/hydrostatic_equilibrium_sphere.cpp` | 265 | Integration of the hydrostatic profile | `generate_P_rho_profile` | [022](issues/022-hse_default_rho_fix_units.md) |
| `src/pgen/cluster/jet_coords.hpp` | 121 | Coordinates of the (precessing) jet | `JetCoords`, `JetCoordsFactory` | [069](issues/069-cluster-in-jet-precession-ignored.md) |
| `src/pgen/cluster/JetCoordsMath.ipynb` | 406 | Symbolic derivation of the jet coordinates | - | none |
| `src/pgen/cluster/magnetic_tower.hpp` | 270 | Potentials and fields of the magnetic tower | `MagneticTowerObj`, `MagneticTower` | none |
| `src/pgen/cluster/magnetic_tower.cpp` | 316 | Injection of the magnetic tower | `PowerSrcTerm`, `FixedFieldSrcTerm`, `ReducePowerContribs`, `AddSrcTerm` | [010](issues/010-tower-power-uses-analytic-field.md), [031](issues/031-tower-energy-uses-stale-prim.md), [070](issues/070-docs-cluster-agn-mismatches.md), [071](issues/071-tower-fixed-mass-rate-ignored.md), [072](issues/072-tower-power-rk-overinjection.md) |
| `src/pgen/cluster/snia_feedback.hpp` | 50 | Declaration | `SNIAFeedback` | none |
| `src/pgen/cluster/snia_feedback.cpp` | 122 | SNIA mass and energy source | `FeedbackSrcTerm` | [009](issues/009-snia_uninitialized_bcg_density.md), [063](issues/063-snia_requires_bcg_when_unused.md) |
| `src/pgen/cluster/stellar_feedback.hpp` | 51 | Declaration | `StellarFeedback` | none |
| `src/pgen/cluster/stellar_feedback.cpp` | 176 | Conversion of cold dense gas to thermal energy | `FeedbackSrcTerm` | [017](issues/017-stellar-feedback-keeps-passive-scalars.md), [023](issues/023-stellar_feedback_abort_at_threshold.md), [024](issues/024-stellar_feedback_stale_prims.md) |

## Review notes

What was checked per file, and observations that were looked at and dismissed or are too minor for an issue. Files are grouped as they were reviewed.


### Core, hydro, solvers, reconstruction, diffusion

- **`src/main.cpp, src/main.hpp`**: Entry point: registers the callbacks of the selected problem generator (`job/problem_id`), initializes Parthenon and runs `HydroDriver`. Enums for fluid, solver, reconstruction etc. and the indices of the conserved/primitive variables. No issues found in the core part.
- **`src/CMakeLists.txt`**: Source list of the executable. No issues found.
- **`src/units.hpp`**: Code units and physical constants (CGS). Constants checked against CODATA/IAU values to the given precision. No issues found.
- **`src/bvals/boundary_conditions_apk.hpp`**: Reflecting boundary conditions for the hydro variables. No issues found (restricted to hydro on purpose, magnetic fields are not flipped).
- **`src/eos/eos.hpp, src/eos/adiabatic_hydro.{hpp,cpp}, src/eos/adiabatic_glmmhd.{hpp,cpp}`**: Ideal gas EOS: conserved to primitive conversion including floors and ceilings, sound and fast magnetosonic speed. No issues found.
- **`src/hydro/hydro.hpp`**: Declarations and callback types. See [052](issues/052-docs-and-inputs-mismatch.md) for the callback signatures in the documentation.
- **`src/hydro/hydro.cpp`**: Hydro package: input parsing, history output, flux functions, timestep estimate, split/unsplit source calls, first-order flux correction (FOFC). Issues: [001](issues/001-fofc-block-boundary-conservation.md), [053](issues/053-fofc-vl2-primitives.md), [014](issues/014-llf-tight-loop-out-of-bounds.md), [005](issues/005-llf-ignores-unsplit-diffusion.md), [016](issues/016-reldivb-history-1d-2d.md), [018](issues/018-strang-source-full-dt.md), [015](issues/015-mhd-only-diffusion-with-euler.md), [013](issues/013-diffusion-without-integrator-ignored.md), [051](issues/051-calc-dt-hyp-false-with-mhd.md), [057](issues/057-unknown-refinement-type-ignored.md), [058](issues/058-unsupported-solver-combination-message.md). Dismissed: "TODO fix scalar fluxes" in `CalculateFluxesTight` is outdated, the LLF solver includes scalars.
- **`src/hydro/hydro_driver.{hpp,cpp}`**: Task lists for the RK/VL2 integration, RKL2 super-time-stepping, AGN triggering, tracers and self-gravity. Issues: [018](issues/018-strang-source-full-dt.md), [053](issues/053-fofc-vl2-primitives.md) (the call sites). RKL2 coefficients checked against Meyer, Balsara & Aslam (2014).
- **`src/hydro/glmmhd/glmmhd.hpp, src/hydro/glmmhd/dedner_source.cpp`**: Divergence cleaning source terms (plain and extended). Issue: [012](issues/012-dedner-extended-1d-out-of-bounds.md). Damping of psi checked (consistent with the order of the integrators).
- **`src/hydro/diffusion/diffusion.{hpp,cpp}`**: Limiters, diffusivities, and dispatch of the diffusive fluxes. No issues found.
- **`src/hydro/diffusion/conduction.cpp`**: Isotropic/anisotropic, fixed/Spitzer conduction with saturation, and timestep estimate. Issues: [004](issues/004-conduction-general-1d-out-of-bounds.md), [003](issues/003-aniso-conduction-2d-ignores-bz.md).
- **`src/hydro/diffusion/viscosity.cpp`**: Isotropic viscosity and timestep estimate. No issues found.
- **`src/hydro/diffusion/resistivity.cpp`**: Ohmic resistivity and timestep estimate. No issue in the file itself, see [015](issues/015-mhd-only-diffusion-with-euler.md) for the missing check.
- **`src/hydro/prolongation/custom_ops.hpp`**: Min-mod prolongation with limited total variation. Issue: [056](issues/056-prolongation-wrong-output-argument.md).
- **`src/hydro/rsolvers/{rsolvers,hydro_hlle,hydro_hllc,hydro_dc_llf,glmmhd_hlle,glmmhd_hlld,glmmhd_dc_llf}.hpp`**: Riemann solvers, checked against the literature including passive scalars. No issues found. Observation (no issue recorded): the MHD solvers use the left and right normal field for the signal speeds, but the solution of the GLM subsystem for the fluxes. For large jumps in the normal field, the estimate of the outer speeds can be slightly too small. In a randomized standalone calculation this never resulted in a negative density.
- **`src/hydro/srcterms/gravitational_field.hpp`**: Source term for a static gravitational field. No issues found.
- **`src/recon/{dc,plm,ppm,weno3,wenoz,limo3}_simple.hpp`**: Reconstruction methods, checked against the references given in the files, including left/right symmetry. No issues found.

### Cluster (setup, clips, SNIA, stellar feedback) and cooling

- **`src/pgen/cluster.cpp`**: Cluster problem generator: `ProblemInitPackageData`, `ProblemGenerator`, unsplit/split source wrappers, `UserWorkBeforeOutput`, tracer jet geometry. Issues: [008](issues/008-dipole_potential_z_component.md), [061](issues/061-gravity_srcterm_no_default.md), [062](issues/062-history_counters_multiple_outputs.md), [060](issues/060-cooling_time_output_uneven_table.md). Looked at and dismissed: curl stencils, energy update for the added uniform field, sigma_v/sigma_b normalisation (correct; single pack enforced in few_modes_ft); jet geometry defaults (match AGNFeedback); clip counters lost on restart (known, FIXME in code); NaN in v_r/theta_sph for a cell centred on the origin and inf in mach_alfven for B=0 (output only); comment "v_A/c_s" at line 363 is wrong, the field is v/v_A.
- **`src/pgen/cluster/cluster_clips.cpp/.hpp`**: Density floor and velocity, Alfven-speed and temperature ceilings within `clip_r`; `ApplyClusterClips`. Issues: [006](issues/006-clips_alfven_ceiling_density_sqrt.md), [007](issues/007-clips_stale_velocity_after_density_raise.md). Dismissed: interior-only loop (a ghost exchange follows in the driver). Note: the clips block is not documented in docs/cluster.md, and the file header names agn_triggering.cpp.
- **`src/pgen/cluster/cluster_reductions.cpp/.hpp`**: History reductions `LocalReduceColdGas`, `LocalReduceAGNExtent`. Issue: [019](issues/019-agn_extent_not_a_maximum.md). Dismissed: cold gas mass (volume weights and threshold conversion are correct; history uses one MeshData with all blocks).
- **`src/pgen/cluster/cluster_utils.hpp`**: `AddDensityToConsAtFixedVel(Temp)`. No issues found (the energy terms are correct if prim and cons are in sync; see [024](issues/024-stellar_feedback_stale_prims.md) for a caller where they are not).
- **`src/pgen/cluster/cluster_gravity.hpp`**: NFW + Hernquist + point-mass acceleration `g_from_r` and density `rho_from_r`. Issue: [009](issues/009-snia_uninitialized_bcg_density.md). Dismissed: the enclosed-mass formulas, the NFW scale radius and rho_crit agree with docs and references; the comma after `calc_g_const_smbh(...)` is harmless; `alpha_bcg_s`/`beta_bcg_s` are read but unused.
- **`src/pgen/cluster/entropy_profiles.hpp`**: ACCEPT profile K(r). No issues found.
- **`src/pgen/cluster/hydrostatic_equilibrium_sphere.cpp/.hpp`**: Integrates dP/dr = -rho g from r_fix with RK4; `generate_P_rho_profile`, `P_from_r`, `rho_from_r`. Issue: [022](issues/022-hse_default_rho_fix_units.md). Dismissed: the P-K-rho relations are mutual inverses and consistent with K = kT/ne^(2/3); the absolute tolerance kRTol=1e-15 looks unsafe for large code units, but a replica over 150 random grids in Mpc, kpc and cm units and four kpc runs gave no failure; a cell centred exactly at r=0 without smoothing would get NaN (needs an odd number of cells); `r_sampling` is not validated (values near 1 leave no margin at the profile ends; not tested).
- **`src/pgen/cluster/snia_feedback.cpp/.hpp`**: Mass and energy source proportional to the BCG density. Issues: [009](issues/009-snia_uninitialized_bcg_density.md) (root cause in cluster_gravity.hpp), [063](issues/063-snia_requires_bcg_when_unused.md). Dismissed: start-of-stage velocity for the added momentum (first-order splitting error).
- **`src/pgen/cluster/stellar_feedback.cpp/.hpp`**: Converts cold dense gas to thermal energy. Issues: [024](issues/024-stellar_feedback_stale_prims.md), [023](issues/023-stellar_feedback_abort_at_threshold.md). Dismissed: efficiency*c^2 normalisation and removal at fixed temperature are correct. `exclusion_radius` (falls back to the AGN accretion radius) is missing from docs/cluster.md.
- **`src/hydro/srcterms/tabular_cooling.cpp/.hpp`**: Table input, rk12/rk45 subcycling, Townsend exact integration, cooling timestep. Issues: [025](issues/025-townsend_unit_slope.md), [021](issues/021-cooling_optimal_step_exponent.md), [020](issues/020-cooling_lambda_units_inverted.md), [064](issues/064-townsend_above_table_slope.md), [059](issues/059-cooling_table_upper_end_out_of_bounds.md), [060](issues/060-cooling_time_output_uneven_table.md). Dismissed: RKF45 coefficients are correct; Townsend agrees with a reference to 1e-7 on the Schure 1Z and Gnat-Sternberg 0.001Z-0.1Z tables; Townsend clamps to the table floor and not to a higher hydro/Tfloor, but ConsToPrim applies that floor afterwards; Townsend arguments below the table become NaN and fall back to the floor as intended; `d_e_err = 0` (MANUAL REVIEW comment) is safe, since sub_t is already at dt; max_iter cannot be exceeded. `TestCoolingTable` is never called.
- **`src/units.hpp`**: cgs constants and code-unit conversions. No issues found (derived units, Heaviside-Lorentz factor and constants checked). `mbar` uses the atomic mass unit while `mbar_over_kb`, HSE and stellar feedback use m_H, a 0.8% inconsistency in src/hydro/hydro.cpp:528 and agn_triggering.cpp:79.

### Cluster (AGN feedback, magnetic tower) and turbulence

- **`src/pgen/cluster/agn_feedback.cpp/.hpp`**: `AGNFeedback`: power and mass rate from triggering plus fixed power, thermal dump, kinetic jet, ceilings, call of the magnetic tower. Entry points: constructor, `GetFeedbackPower`, `GetFeedbackMassRate`, `FeedbackSrcTerm`. Issues: [028](issues/028-agn-triggered-jet-temperature-offset.md), [027](issues/027-agn-jet-velocity-check-absolute-tolerance.md), [066](issues/066-agn-feedback-ceilings-use-stale-prim.md). Dismissed: feedback normalized with the analytic instead of the discrete volume (documented limitation for the jet); NaN mass fractions for purely magnetic feedback with disabled tower mass injection (all comparisons are false, no effect); reordered initializers of 86bb9519 (match the declaration order).
- **`src/pgen/cluster/agn_triggering.cpp/.hpp`**: `AGNTriggering`: cold gas, boosted Bondi and Booth-Schaye rates, removal of accreted gas, time step limit, text output. Entry points: `AGNTriggering{Reset,Reduce,MPIReduce,Finalize}Triggering`, `GetAccretionRate`, `EstimateTimeStep`. Issues: [026](issues/026-agn-accretion-keeps-passive-scalars.md), [065](issues/065-agn-bondi-nan-zero-mass.md), [068](issues/068-agn-triggering-params-not-validated.md), [067](issues/067-agn-triggering-file-duplicate-lines.md), [070](issues/070-docs-cluster-agn-mismatches.md). Dismissed: removal in ghost cells (only interior cells are reduced, ghosts are exchanged later); reductions are global and accumulate correctly over partitions; missing time step limit in the first cycle and file truncation upon restart (both documented in comments); comment that the file is not reduced across ranks is outdated.
- **`src/pgen/cluster/jet_coords.hpp`**: `JetCoords`/`JetCoordsFactory`: rotation between simulation and (precessing) jet frame. Issues: only the parameter names in cluster.in ([069](issues/069-cluster-in-jet-precession-ignored.md)). Position and vector transformations are inverse to each other; r=0 is safe as cos=sin=0 only drops the r/theta components.
- **`src/pgen/cluster/JetCoordsMath.ipynb`**: sympy derivation of the rotations. No issues found; both transformations agree term by term with jet_coords.hpp.
- **`src/pgen/cluster/magnetic_tower.cpp/.hpp`**: `MagneticTower(Obj)`: Li tower and donut potential/field, mass injection, energy normalization. Entry points: `PowerSrcTerm`, `FixedFieldSrcTerm`, `AddInitialFieldToPotential`, `MagneticTowerReducePowerContribs`. Issues: [010](issues/010-tower-power-uses-analytic-field.md), [031](issues/031-tower-energy-uses-stale-prim.md), [072](issues/072-tower-power-rk-overinjection.md), [071](issues/071-tower-fixed-mass-rate-ignored.md). Dismissed: curl of both potentials equals the coded fields, quadratic equation and Gaussian mass normalization are right; mass added without momentum/energy is a consistent addition of cold gas at rest. Suspicious but not recorded: unknown potential_type strings are treated as undefined and only abort in the kernel once the tower is used.
- **`src/pgen/turbulence.cpp`**: driven turbulence: initial fields, `Driving` (generate, perturb, rescale, inject blobs), restart state, derived outputs, tracer density history. Issues: [032](issues/032-turb-hst-temperature-stale.md), [074](issues/074-turb-correlations-header-split.md), [073](issues/073-turb-b0-zero-nan-field.md), [075](issues/075-turb-no-forcing-power-nan.md). Dismissed: momentum removal, rms normalization and energy update are right; restart from cycle 5 gives the same final data as an uninterrupted run and 3 ranks the same history as 1; history values are volume integrals, not means (unit box is assumed in the docs); lookback table sizes 40/56 match the loops. Suspicious but not recorded: InjectBlob does not scale passive scalars with the density (dilutes the concentration; intent unclear).
- **`src/utils/few_modes_ft.cpp/.hpp`**: `FewModesFT`: OU process in spectral space and explicit inverse FT, `MakeRandomModes`. Issues: [029](issues/029-fmft-phase-shift-refined-levels.md), [030](issues/030-fmft-random-modes-zero-mode.md). Dismissed: OU coefficients, projection and Box-Muller are right; negative modulo in ghost zones is harmless (periodic phase); 64-bit modulo of 86bb9519 is right; RNG is identical on all ranks as a single pack per rank is enforced; phases are reset after remeshing (AMR run checked).
- **Checks with all patches applied together**: the suites cluster_magnetic_tower, cluster_agn_triggering, cluster_hydro_agn_feedback and cluster_tracers pass. The full turbulence suite was not completed (stopped at t=3.45 of 5 for time); instead a 15 cycle uniform-grid run with tracers gives restart data and history identical to HEAD.

### Self-gravity, tracers, refinement

- **`src/self_gravity/poisson_equation.hpp`**: Poisson operator (face fluxes of phi, Laplacian, diagonal) for Parthenon's BiCGSTAB and multigrid solvers. No issues found.
- **`src/self_gravity/self_gravity.hpp`**: Field and boundary condition declarations and function interfaces. No issues found.
- **`src/self_gravity/self_gravity.cpp`**: `Initialize` (parameters, fields, solver), `FillPoissonRHS` (4 pi G rho, minus the mean with `swindle`), momentum and energy source terms. Issues: [039](issues/039-uniform-density-swindle-aborts.md), [038](issues/038-relative-tolerance-warm-start.md). Dismissed: all-Neumann boundaries without swindle have no solution, but this is documented and fails loudly; grav_phi in an output directly after remeshing is prolongated or restricted, not solved, which is harmless as the next step solves again.
- **`src/self_gravity/self_gravity_driver.cpp`**: Tasks that solve for the potential at the start of a step and between stages (`AddSolvePoissonTasks`, `AddStepStartTasks`). Issues: [039](issues/039-uniform-density-swindle-aborts.md), [038](issues/038-relative-tolerance-warm-start.md), [077](issues/077-grav-phi-zero-in-initial-output.md). Dismissed: restarted runs deviate at 5e-10 (relative) since the potential is solved again from a cold start, documented; pack_size and 1 vs 3 ranks agree to 1e-15.
- **`src/particles/custom_rng.hpp`**: Hash based random numbers and `SeedFromIndices`. Issue: [034](issues/034-injection-seed-time-units.md). Dismissed: xor of index multiples can collide, measured fraction at most 2e-4.
- **`src/particles/particles_utils.hpp`**: Criteria enum, reference level scaling. Issue: [079](issues/079-reference-level-1d-scaling.md).
- **`src/particles/particles_utils.cpp`**: `InjectParticles`, `RemoveParticles`, injection criteria. Issue: [034](issues/034-injection-seed-time-units.md). Dismissed: injected tracers get t^n and are advected in the same step, consistent; `tracers_offsets` is not moved by load balancing, but injection with adaptive meshes is rejected. Note: tracer jet parameters are restored from the restart file while the AGN feedback reads the input again (src/pgen/cluster.cpp:479-481), so changing the jet geometry on restart makes them disagree (code reading only).
- **`src/particles/tracers/tracers.hpp`**: Types, `AddCellDerivatives`, interpolation helpers. Issue: [080](issues/080-tracer-derivatives-1d-out-of-bounds.md).
- **`src/particles/tracers/tracers.cpp`**: Parameters, seeding, mass flux accumulation, advection (vinterp, montecarlo, ito), recentering and field sampling. Issues: [037](issues/037-montecarlo-coarse-fine-second-layer.md), [035](issues/035-ito-tracers-leak-through-reflecting-walls.md), [033](issues/033-initial-seeding-rng-pool.md), [081](issues/081-user-seed-without-callback.md) (and the test [076](issues/076-cluster-ito-tracers-test-tolerance.md)). Checked without finding: stage weights of the accumulated mass flux match the RK recursion for rk2, rk3 and vl2, also with RKL2; uninterrupted, restarted and 3 rank runs are bitwise identical for all methods; the Ito-3 distribution has the correct mean, variance and skewness. Dismissed: Ito tracers show a density deviation at refinement jumps (+28% in the first fine column downstream, -16% in the coarse column upstream of a coarse-fine face), inherent to interpolated moments and documented as untested with AMR; the FillTracerMCell task has no explicit dependency on the update, but the order holds with the single threaded task pool.
- **`src/refinement/refinement.hpp`**: Declarations. No issues found.
- **`src/refinement/gradient.cpp`**: `PressureGradient`, `VelocityGradient`. Issues: [078](issues/078-pressure-gradient-1d-noop.md), [082](issues/082-velocity-gradient-1d-out-of-bounds.md).
- **`src/refinement/jeans.cpp`**: Refinement by number of cells per Jeans length. No issues found. Dismissed: it uses the adiabatic sound speed, 18% above the isothermal one for the collapse_be setup.
- **`src/refinement/other.cpp`**: `MaxDensity`. Issue: [036](issues/036-maxdensity-reads-ghost-cell.md).
- **`src/pgen/collapse_be.cpp`**: Collapse of a Bonnor-Ebert sphere. No issues found. Dismissed: rotation direction, free-fall time and mass formulas checked.
- **`src/pgen/gravity_slab.cpp`**: Slab in hydrostatic equilibrium for the self-gravity test. No issues found.
- **`src/pgen/jeans.cpp`**: Jeans instability in 1D, 2D and 3D. No issues found. Dismissed: isothermal pressure perturbation in an adiabatic gas, deliberate, the test projects onto the growing mode.

### Problem generators

All example inputs (advection_3d, blast_3d_amr, blast_image, cloud, cpaw, diffusion, field_loop, kh-shear-lecoanet_2d, linear_wave1d, linear_wave3d, lw_implode, orszag_tang, rand_blast, shattering, sod) ran for 3 cycles at reduced resolution with the sanitizer/bounds check build without any report.

- **`src/pgen/CMakeLists.txt`**: Adds all problem generators (including the cluster files) to the target. No issues found, all files are listed.
- **`src/pgen/pgen.hpp`**: Declarations of the callbacks, one namespace per problem generator. No issues found. The registration in src/main.cpp was checked against it and is consistent; the leftover `rand_blast` package callback is part of [093](issues/093-rand-blast-hello-world.md).
- **`src/pgen/advection.cpp`**: Advects a Gaussian-like overdensity. `InitUserMeshData` rescales `tlim`, `ProblemGenerator` sets the ICs. Issue: [083](issues/083-advection-period.md). Dismissed: `tlim` is rescaled again on restart, but the restart file contains the original value (see [011](issues/011-shattering-restart-loses-rescaled-times.md)), so the result is correct with the current Parthenon. The "cubic box centered at 0" limitation is a documented TODO.
- **`src/pgen/blast.cpp`**: Spherical blast wave with an optional density map from a PBM image. `InitUserMeshData` reads the image, `UserWorkAfterLoop` frees it. Issues: [040](issues/040-blast-image-out-of-bounds.md), [084](issues/084-blast-pbm-row-padding.md), [089](issues/089-gamma-default-integer-division.md). Dismissed: no magnetic field with MHD (B stays 0, which is consistent), commented out pressure for the image (deliberate). Every rank prints "Loading ..." (cosmetic).
- **`src/pgen/cloud.cpp`**: Cloud in wind with inflow boundary, time rescaling and scalar based refinement. Issues: [041](issues/041-cloud-oblique-field-is-transverse.md), [042](issues/042-cloud-user-refinement-no-scalars.md), [085](issues/085-cloud-refinement-off-by-one.md), [086](issues/086-cloud-rescale-requires-output-dt.md), and the restart part of [011](issues/011-shattering-restart-loses-rescaled-times.md). Dismissed: `InflowWindX2` doesn't set the transverse momenta, zero field components, psi and scalars. They remain at 0 from the allocation, which is the correct inflow state (ghost zones checked after 60 cycles with MHD and two levels). It would be more robust to set them.
- **`src/pgen/cpaw.cpp`**: Circularly polarized Alfven wave with L1 error output. Issues: [049](issues/049-mhd-wave-pgens-1d-2d-heap-corruption.md), [043](issues/043-cpaw-error-not-mpi-reduced.md), [087](issues/087-cpaw-error-not-volume-weighted.md), [046](issues/046-linear-wave-2d-default-angle.md), [048](issues/048-mhd-pgens-no-fluid-check.md). Dismissed: signs of velocity and field for left and right polarization (consistent with propagation along and against B). The error is only meaningful after full periods, `tlim` isn't adjusted automatically (as in Athena++).
- **`src/pgen/diffusion.cpp`**: Step function, ring and Gaussian ICs for the diffusion tests. Issue: [048](issues/048-mhd-pgens-no-fluid-check.md) (iprob 21 and 22). Dismissed: the effective coefficient for iprob=10 is only valid for |B| = 1 (documented in the code). r = 0 in the ring setups gives NaN if a cell center is exactly at the origin, i.e., only for an odd number of cells.
- **`src/pgen/field_loop.cpp`**: Field loop advection with a custom div B history output. Issues: [045](issues/045-field-loop-restart-inf-divb.md), [044](issues/044-field-loop-reldivb-2d-length.md), [088](issues/088-field-loop-density-loop.md), [048](issues/048-mhd-pgens-no-fluid-check.md). Not recorded: an unknown `iprob` silently gives B = 0, and 1D isn't rejected although documented as unsupported.
- **`src/pgen/kh.cpp`**: Kelvin-Helmholtz setups (iprob 2 to 5). Issue: [090](issues/090-kh-iprob1-not-implemented.md). Dismissed: the velocity of iprob=5 is +-vflow/2 (stated in the comments to follow the Athena++ paper). Not recorded: passive scalars are only initialized for iprob=2 and remain 0 for the others; the comment for iprob=3 has the densities swapped; the comment on "a sound speed of 1" for iprob=5 doesn't match p = 2.5.
- **`src/pgen/linear_wave.cpp`**: Hydro linear waves with L1 error output. Issues: [046](issues/046-linear-wave-2d-default-angle.md), [091](issues/091-linear-wave-error-file-nx3.md), [092](issues/092-linear-wave-flag-unchecked.md). Eigenvalues and left/right eigenvectors were verified numerically against the flux Jacobian (error < 1e-9, with and without background flow). Volume weighting and MPI reduction are correct. `MaxV2`, `A1` to `A3`, `dby` and `dbz` are unused. Repeated `tlim` rescaling on restart: see advection.cpp.
- **`src/pgen/linear_wave_mhd.cpp`**: MHD linear waves with L1 error output and an optional max |v2| history output. Issues: [049](issues/049-mhd-wave-pgens-1d-2d-heap-corruption.md), [046](issues/046-linear-wave-2d-default-angle.md), [092](issues/092-linear-wave-flag-unchecked.md), [048](issues/048-mhd-pgens-no-fluid-check.md). Eigensystem verified like for hydro. Dismissed: the total energy uses the analytic field and B a finite difference curl; the difference is second order (as in Athena++).
- **`src/pgen/lw_implode.cpp`**: Liska & Wendroff implosion. Issue: [047](issues/047-lw-implode-y0-per-block.md).
- **`src/pgen/orszag_tang.cpp`**: Orszag-Tang vortex. Issue: [048](issues/048-mhd-pgens-no-fluid-check.md). The changed signs compared to the reference are correct for a domain from -0.5 to 0.5. The domain itself is not checked.
- **`src/pgen/rand_blast.cpp`**: Random blasts (Balsara & Kim 2004) as first order source term. Issues: [094](issues/094-rand-blast-skips-blasts.md), [093](issues/093-rand-blast-hello-world.md), [089](issues/089-gamma-default-integer-division.md), [048](issues/048-mhd-pgens-no-fluid-check.md). The blast selection only depends on time, so restarts are fine. The table of positions couldn't be compared with the paper (no network). The file header is a copy of the one of cpaw.cpp.
- **`src/pgen/shattering.cpp`**: Multi cloud shattering. Issues: [011](issues/011-shattering-restart-loses-rescaled-times.md), [050](issues/050-shattering-noise-identical-per-block.md), [095](issues/095-shattering-box-origin-unchecked.md), [096](issues/096-shattering-input-absolute-path.md), and [086](issues/086-cloud-rescale-requires-output-dt.md). Dismissed: density and energy are multiplied by the same random number, i.e., the temperature is uniform and the pressure is perturbed (docs don't specify it).
- **`src/pgen/sod.cpp`**: Shock tube along x1. No issues found. Unset momenta remain 0 from the allocation.
