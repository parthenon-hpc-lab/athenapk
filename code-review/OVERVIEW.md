# Code review of `src`: overview

Reviewed: commit 86bb9519 (branch `pgrete/code-review`), all 95 tracked files in `src`. Dependencies in `external` were not reviewed.

**96 issues: 2 critical, 9 high, 39 medium, 46 low.** 90 were confirmed by running the code, the
other 6 ([041](issues/041-cloud-oblique-field-is-transverse.md), [052](issues/052-docs-and-inputs-mismatch.md), [053](issues/053-fofc-vl2-primitives.md), [054](issues/054-inconsistent-mean-molecular-mass.md), [056](issues/056-prolongation-wrong-output-argument.md), [089](issues/089-gamma-default-integer-division.md)) by code trace or calculation. 89 have a patch.

- [INVENTORY.md](INVENTORY.md): all source files with purpose, entry points, issues, and notes on what was checked and dismissed
- [issues/](issues): one explanation (`.md`) and one patch (`.patch`) per issue, some with a reproducer (`.repro.*`; `$SP` in these scripts is the scratch folder used for the review and has to be adjusted)
- [repro/](repro): reproducers shared by several issues, with their helper files
- [combined.patch](combined.patch): all 89 patches with conflicts resolved

The review and the patches were created with AI assistance (Claude). None of the patches has been reviewed by a human or committed.

## Where to start

1. [001](issues/001-fofc-block-boundary-conservation.md): `first_order_flux_correct` violates conservation at every MeshBlock boundary next to a corrected cell. The energy error is up to 2.4 % in a blast wave test and the solution depends on the block size.
2. [002](issues/002-turbulence-second-restart-state.md): turbulence runs that were restarted more than once repeat the forcing from the first restart file. The cause is in Parthenon (`ParameterInput::Set*` does not replace the original string that is written to restart files). The same cause affects restarts of `shattering` ([011](issues/011-shattering-restart-loses-rescaled-times.md)) and should be fixed upstream. Note that `advection` and the linear waves rely on the present behavior (see [011](issues/011-shattering-restart-loses-rescaled-times.md)).
3. The high severity issues, all of which silently give wrong results: cluster runs with SNIA feedback ([009](issues/009-snia_uninitialized_bcg_density.md)), clips ([006](issues/006-clips_alfven_ceiling_density_sqrt.md), [007](issues/007-clips_stale_velocity_after_density_raise.md)) or magnetic feedback with a tilted donut ([010](issues/010-tower-power-uses-analytic-field.md)), and conduction in 1D and 2D ([003](issues/003-aniso-conduction-2d-ignores-bz.md), [004](issues/004-conduction-general-1d-out-of-bounds.md)).

## Severity

| Severity | Meaning |
|---|---|
| Critical | Silently wrong results in a production feature that is commonly used |
| High | Silently wrong results in a supported, but less common setup |
| Medium | Abort or out-of-bounds access in a supported setup, wrong diagnostics, or wrong results in rare or limited cases |
| Low | Missing input checks, inaccurate documentation, small or cosmetic problems |

## Issues

### Critical (2)

| ID | Issue | Area | Location | Changes results | Confirmed by | Patch |
|---|---|---|---|---|---|---|
| [001](issues/001-fofc-block-boundary-conservation.md) | First-order flux correction breaks conservation at MeshBlock boundaries | core | `src/hydro/hydro.cpp:1284` ... | yes, whenever a cell next to a block boundary is corrected (identical otherwise) | run | [patch](issues/001-fofc-block-boundary-conservation.patch) |
| [002](issues/002-turbulence-second-restart-state.md) | Turbulence: every restart after the first resets the forcing to the state of the first restart file | core | `src/pgen/turbulence.cpp:195-224` ... | yes, for runs restarted more than once (identical otherwise) | run | [patch](issues/002-turbulence-second-restart-state.patch) |

### High (9)

| ID | Issue | Area | Location | Changes results | Confirmed by | Patch |
|---|---|---|---|---|---|---|
| [003](issues/003-aniso-conduction-2d-ignores-bz.md) | Anisotropic conduction in 1D/2D ignores Bz when normalizing the field direction | core | `src/hydro/diffusion/conduction.cpp:335` ... | yes, for the affected setups | run | [patch](issues/003-aniso-conduction-2d-ignores-bz.patch) |
| [004](issues/004-conduction-general-1d-out-of-bounds.md) | Spitzer and anisotropic conduction read out of bounds in 1D and diffuse at a wrong rate | core | `src/hydro/diffusion/conduction.cpp:294` | yes, in 1D only | run | [patch](issues/004-conduction-general-1d-out-of-bounds.patch) |
| [005](issues/005-llf-ignores-unsplit-diffusion.md) | `riemann = llf` silently ignores all diffusive processes with the unsplit integrator | core | `src/hydro/hydro.cpp:1016` | yes, for the affected combination | run | [patch](issues/005-llf-ignores-unsplit-diffusion.patch) |
| [006](issues/006-clips_alfven_ceiling_density_sqrt.md) | The Alfven-speed ceiling clip sets the density to sqrt(B^2/vA_ceil^2) instead of B^2/vA_ceil^2 | cluster/cooling | `src/pgen/cluster/cluster_clips.cpp:137` | yes, for every run in which the vA clip triggers; no existing test covers it | run | [patch](issues/006-clips_alfven_ceiling_density_sqrt.patch) |
| [007](issues/007-clips_stale_velocity_after_density_raise.md) | Cluster clips keep the pre-floor velocity after raising the density, so the velocity ceiling removes far too much energy | cluster/cooling | `src/pgen/cluster/cluster_clips.cpp:100-101` | yes, for runs in which more than one of these clips triggers in the same cell | run | [patch](issues/007-clips_stale_velocity_after_density_raise.patch) |
| [008](issues/008-dipole_potential_z_component.md) | The z component of the dipole vector potential is identically zero (mx*y - mx*y) | cluster/cooling | `src/pgen/cluster.cpp:621` | yes, for dipoles that are not aligned with z | run | [patch](issues/008-dipole_potential_z_component.patch) |
| [009](issues/009-snia_uninitialized_bcg_density.md) | SNIA feedback uses an uninitialised BCG density normalisation, so injected mass and energy are arbitrary | cluster/cooling | `src/pgen/cluster/cluster_gravity.hpp:145-155` ... | yes, for all runs with SNIA feedback; no existing test covers it | run | [patch](issues/009-snia_uninitialized_bcg_density.patch) |
| [010](issues/010-tower-power-uses-analytic-field.md) | Magnetic feedback with a tilted donut injects up to twice the requested magnetic power | cluster/turbulence | `src/pgen/cluster/magnetic_tower.cpp:184` | yes (all runs with powered magnetic feedback; <1% for Li and aligned donut, large for a tilted donut) | run | [patch](issues/010-tower-power-uses-analytic-field.patch) |
| [011](issues/011-shattering-restart-loses-rescaled-times.md) | Restarted `shattering` runs use the original instead of the rescaled `tlim` and output `dt` | problem generators | `src/pgen/shattering.cpp:164` ... | no for runs without restart; yes for restarted runs | run | [patch](issues/011-shattering-restart-loses-rescaled-times.patch) |

### Medium (39)

| ID | Issue | Area | Location | Changes results | Confirmed by | Patch |
|---|---|---|---|---|---|---|
| [012](issues/012-dedner-extended-1d-out-of-bounds.md) | The extended Dedner source reads out of bounds in 1D and aborts | core | `src/hydro/glmmhd/dedner_source.cpp:31` | yes, for 1D only | run | [patch](issues/012-dedner-extended-1d-out-of-bounds.patch) |
| [013](issues/013-diffusion-without-integrator-ignored.md) | Enabled diffusive processes are silently ignored if no diffusion integrator is set | core | `src/hydro/hydro.cpp:711` | no (affected runs now fail with a message) | run | [patch](issues/013-diffusion-without-integrator-ignored.patch) |
| [014](issues/014-llf-tight-loop-out-of-bounds.md) | `riemann = llf` accesses memory out of bounds and aborts in 1D and 2D | core | `src/hydro/hydro.cpp:1043` | no (3D is unchanged; 1D/2D did not work) | run | [patch](issues/014-llf-tight-loop-out-of-bounds.patch) |
| [015](issues/015-mhd-only-diffusion-with-euler.md) | Resistivity and anisotropic conduction with `fluid = euler` access nonexistent magnetic fields | core | `src/hydro/hydro.cpp:572` ... | no | run | [patch](issues/015-mhd-only-diffusion-with-euler.patch) |
| [016](issues/016-reldivb-history-1d-2d.md) | `relDivB` in the history output depends on the x3 extent in 2D and reads out of bounds in 1D | core | `src/hydro/hydro.cpp:189` | diagnostic only (2D and 1D MHD history files) | run | [patch](issues/016-reldivb-history-1d-2d.patch) |
| [017](issues/017-stellar-feedback-keeps-passive-scalars.md) | Stellar feedback removes gas but not its passive scalars, so tracer concentrations grow far above one | core | `src/pgen/cluster/stellar_feedback.cpp:159` | yes (only the passive scalars; the gas is unchanged) | run | [patch](issues/017-stellar-feedback-keeps-passive-scalars.patch) |
| [018](issues/018-strang-source-full-dt.md) | Strang split sources are applied with the full timestep twice | core | `src/hydro/hydro.cpp:272` | no for in-tree problems; yes for downstream users of the callback | run | [patch](issues/018-strang-source-full-dt.patch) |
| [019](issues/019-agn_extent_not_a_maximum.md) | The agn_extent history variable is the radius of the last tracer cell visited, not the maximum, and is NaN if there is none | cluster/cooling | `src/pgen/cluster/cluster_reductions.cpp:90-96` | no for the evolution; yes for the `agn_extent` history column | run | [patch](issues/019-agn_extent_not_a_maximum.patch) |
| [020](issues/020-cooling_lambda_units_inverted.md) | `cooling/lambda_units_cgs` is applied inversely: a factor of 10 makes cooling 10 times slower | cluster/cooling | `src/hydro/srcterms/tabular_cooling.cpp:50-51` | no for `lambda_units_cgs = 1` (all inputs and tests in the repository); yes otherwise | run | [patch](issues/020-cooling_lambda_units_inverted.patch) |
| [021](issues/021-cooling_optimal_step_exponent.md) | The adaptive cooling subcycler uses the inverse of the correct step-size exponent, causing up to ~15 times more RK steps than needed | cluster/cooling | `src/hydro/srcterms/tabular_cooling.hpp:50` | yes, at the level of the integration tolerance | run | [patch](issues/021-cooling_optimal_step_exponent.patch) |
| [022](issues/022-hse_default_rho_fix_units.md) | The default `rho_fix` is converted with kpc^3 instead of cm^3 and is wrong by a factor of about 3e64 | cluster/cooling | `src/pgen/cluster/hydrostatic_equilibrium_sphere.cpp:54-55` | only for runs relying on the default (all inputs in the repository set it) | run | [patch](issues/022-hse_default_rho_fix_units.patch) |
| [023](issues/023-stellar_feedback_abort_at_threshold.md) | Stellar feedback aborts the run if a cold cell sits exactly at the density threshold | cluster/cooling | `src/pgen/cluster/stellar_feedback.cpp:144-147` | no (only avoids the abort, or a conversion of a round-off amount of mass) | run | [patch](issues/023-stellar_feedback_abort_at_threshold.patch) |
| [024](issues/024-stellar_feedback_stale_prims.md) | Stellar feedback evaluates its criteria and the removed mass from primitives that are out of sync with the updated state | cluster/cooling | `src/pgen/cluster/stellar_feedback.cpp:144-160` | yes, for runs with stellar feedback | run | [patch](issues/024-stellar_feedback_stale_prims.patch) |
| [025](issues/025-townsend_unit_slope.md) | Townsend cooling breaks for table intervals with power-law slope 1: it aborts, or loses all accuracy and can heat the gas | cluster/cooling | `src/hydro/srcterms/tabular_cooling.cpp:247-248` | yes, only for tables with such an interval | run | [patch](issues/025-townsend_unit_slope.patch) |
| [026](issues/026-agn-accretion-keeps-passive-scalars.md) | Removing accreted gas does not remove passive scalars, so the AGN tracer concentration grows above one | cluster/turbulence | `src/pgen/cluster/agn_triggering.cpp:189` | yes (only the passive scalars; gas is unchanged) | run | [patch](issues/026-agn-accretion-keeps-passive-scalars.patch) |
| [027](issues/027-agn-jet-velocity-check-absolute-tolerance.md) | Valid kinetic_jet_velocity settings are rejected at startup due to an absolute round-off tolerance | cluster/turbulence | `src/pgen/cluster/agn_feedback.cpp:136-139` | no (only allows runs that aborted before) | run | [patch](issues/027-agn-jet-velocity-check-absolute-tolerance.patch) |
| [028](issues/028-agn-triggered-jet-temperature-offset.md) | Triggered kinetic jets are hotter than the configured kinetic_jet_temperature | cluster/turbulence | `src/pgen/cluster/agn_feedback.cpp:117` ... | yes, if fixed | run | none |
| [029](issues/029-fmft-phase-shift-refined-levels.md) | Few-modes Fourier fields are shifted on refined levels and thus discontinuous at level boundaries | cluster/turbulence | `src/utils/few_modes_ft.cpp:206` | yes (only meshes with refinement; mainly the refined blocks, root blocks only through the global normalization) | run | [patch](issues/029-fmft-phase-shift-refined-levels.patch) |
| [030](issues/030-fmft-random-modes-zero-mode.md) | Random mode selection can pick k=0 so that large scale cluster perturbations abort at startup | cluster/turbulence | `src/utils/few_modes_ft.cpp:439` | no (only allows runs that aborted before) | run | [patch](issues/030-fmft-random-modes-zero-mode.patch) |
| [031](issues/031-tower-energy-uses-stale-prim.md) | Fixed-rate magnetic tower adds the wrong energy because it uses the not yet updated prim magnetic field | cluster/turbulence | `src/pgen/cluster/magnetic_tower.cpp:127` | yes (only for fixed_field_rate != 0) | run | [patch](issues/031-tower-energy-uses-stale-prim.patch) |
| [032](issues/032-turb-hst-temperature-stale.md) | Temperature in the turbulence history file is outdated | cluster/turbulence | `src/pgen/turbulence.cpp:63` | no (diagnostic only) | run | [patch](issues/032-turb-hst-temperature-stale.patch) |
| [033](issues/033-initial-seeding-rng-pool.md) | Random initial tracer positions depend on the hardware, and consecutive `initial_rng_seed` values only shift the pattern by one block | gravity/tracers/refinement | `src/particles/tracers/tracers.cpp:724-727` | yes, all initial random positions change; reference data of the turbulence test must be regenerated | run | [patch](issues/033-initial-seeding-rng-pool.patch) |
| [034](issues/034-injection-seed-time-units.md) | Tracer injection hashes `time * 1e9` as an integer, so with large or small code time units the same cells are selected in every step | gravity/tracers/refinement | `src/particles/custom_rng.hpp:60-75` ... | yes, all runs with dynamic injection draw different (equally valid) random numbers; reference data of cluster_tracers, cluster_tracers_rkl2 and cluster_ito_tracers must be regenerated | run | [patch](issues/034-injection-seed-time-units.patch) |
| [035](issues/035-ito-tracers-leak-through-reflecting-walls.md) | Ito tracers are lost through reflecting walls because the random kick can cross them | gravity/tracers/refinement | `src/particles/tracers/tracers.cpp:1187-1189` | yes, for this combination only | run | [patch](issues/035-ito-tracers-leak-through-reflecting-walls.patch) |
| [036](issues/036-maxdensity-reads-ghost-cell.md) | The `maxdensity` refinement criterion includes one ghost cell on the outer x1 side, so refinement is not symmetric in x1 | gravity/tracers/refinement | `src/refinement/other.cpp:32` | yes (blocks left of a dense region are no longer refined because of their neighbor) | run | [patch](issues/036-maxdensity-reads-ghost-cell.patch) |
| [037](issues/037-montecarlo-coarse-fine-second-layer.md) | Monte Carlo tracers entering a finer block are spread over two fine cell layers although the gas only enters the first, halving the tracer density along the interface | gravity/tracers/refinement | `src/particles/tracers/tracers.cpp:1150-1153` | yes, for these runs (tracer positions after a coarse-to-fine crossing) | run | [patch](issues/037-montecarlo-coarse-fine-second-layer.patch) |
| [038](issues/038-relative-tolerance-warm-start.md) | The relative Poisson tolerance is measured against the warm-started residual, so solves after the first must reach an unattainable tolerance and the run aborts | gravity/tracers/refinement | `src/self_gravity/self_gravity_driver.cpp:104` ... | yes, within the solver tolerance (looser stopping for warm-started solves) | run | none |
| [039](issues/039-uniform-density-swindle-aborts.md) | Self-gravity with mean subtraction aborts on the first solve for (nearly) uniform density because round-off in `rho - mean` is handed to BiCGSTAB | gravity/tracers/refinement | `src/self_gravity/self_gravity_driver.cpp:86` ... | no for runs that work today with a source above the tolerance (jeans output is identical); potentials whose whole source is below `absolute_residual_tolerance` become exactly 0 | run | [patch](issues/039-uniform-density-swindle-aborts.patch) |
| [040](issues/040-blast-image-out-of-bounds.md) | `blast` reads beyond the input image and shifts it by up to one pixel | problem generators | `src/pgen/blast.cpp:162` | yes for runs with input image (shift by at most one pixel) | run | [patch](issues/040-blast-image-out-of-bounds.patch) |
| [041](issues/041-cloud-oblique-field-is-transverse.md) | `mag_field_angle = oblique` of the `cloud` problem gives a purely transverse field | problem generators | `src/pgen/cloud.cpp:81` | yes for those runs, once fixed | calculation | none |
| [042](issues/042-cloud-user-refinement-no-scalars.md) | `cloud` refinement criterion reads out of bounds without passive scalars | problem generators | `src/pgen/cloud.cpp:267` | no | run | [patch](issues/042-cloud-user-refinement-no-scalars.patch) |
| [043](issues/043-cpaw-error-not-mpi-reduced.md) | `cpaw` error is not reduced over MPI ranks and is written by every rank | problem generators | `src/pgen/cpaw.cpp:180` | diagnostic output only (cpaw-errors.dat for more than one rank) | run | [patch](issues/043-cpaw-error-not-mpi-reduced.patch) |
| [044](issues/044-field-loop-reldivb-2d-length.md) | `UserRelDivB` of `field_loop` is dominated by the ignored x3 extent in 2D | problem generators | `src/pgen/field_loop.cpp:87` | diagnostic only (2D) | run | [patch](issues/044-field-loop-reldivb-2d-length.patch) |
| [045](issues/045-field-loop-restart-inf-divb.md) | `UserRelDivB` history output of `field_loop` is infinite after a restart | problem generators | `src/pgen/field_loop.cpp:132` ... | diagnostic only | run | [patch](issues/045-field-loop-restart-inf-divb.patch) |
| [046](issues/046-linear-wave-2d-default-angle.md) | Linear wave and CPAW setups with default angles are not eigenmodes in 1D and 2D | problem generators | `src/pgen/linear_wave.cpp:117` ... | only for 1D/2D runs that rely on the default angles | run | [patch](issues/046-linear-wave-2d-default-angle.patch) |
| [047](issues/047-lw-implode-y0-per-block.md) | `lw_implode` initial conditions depend on the meshblock size and lose their symmetry | problem generators | `src/pgen/lw_implode.cpp:52` | yes for multi-block runs; no for single block runs | run | [patch](issues/047-lw-implode-y0-per-block.patch) |
| [048](issues/048-mhd-pgens-no-fluid-check.md) | MHD problem generators write magnetic fields out of bounds if `hydro/fluid` is not `glmmhd` | problem generators | `src/pgen/orszag_tang.cpp:52` ... | no | run | [patch](issues/048-mhd-pgens-no-fluid-check.patch) |
| [049](issues/049-mhd-wave-pgens-1d-2d-heap-corruption.md) | `cpaw` and `linear_wave_mhd` write out of bounds (and crash) in 1D and 2D | problem generators | `src/pgen/cpaw.cpp:255` ... | no for 3D runs (identical errors); 1D/2D start to work | run | [patch](issues/049-mhd-wave-pgens-1d-2d-heap-corruption.patch) |
| [050](issues/050-shattering-noise-identical-per-block.md) | `shattering` uses the same random perturbations in every meshblock | problem generators | `src/pgen/shattering.cpp:212` | yes (different random realization) | run | [patch](issues/050-shattering-noise-identical-per-block.patch) |

### Low (46)

| ID | Issue | Area | Location | Changes results | Confirmed by | Patch |
|---|---|---|---|---|---|---|
| [051](issues/051-calc-dt-hyp-false-with-mhd.md) | `calc_dt_hyp = false` with MHD divides by a vanishing cleaning speed and aborts | core | `src/hydro/hydro.cpp:143` ... | no | run | [patch](issues/051-calc-dt-hyp-false-with-mhd.patch) |
| [052](issues/052-docs-and-inputs-mismatch.md) | Documentation of source callbacks, ghost zones and custom timestep does not match the code | core | `docs/user_pgen.md:80` ... | no | code trace | [patch](issues/052-docs-and-inputs-mismatch.patch) |
| [053](issues/053-fofc-vl2-primitives.md) | First-order flux correction uses the half-step primitives for the full step of VL2 | core | `src/hydro/hydro.cpp:1299` ... | yes, in corrected cells of VL2 runs | code trace | [patch](issues/053-fofc-vl2-primitives.patch) |
| [054](issues/054-inconsistent-mean-molecular-mass.md) | Mean molecular mass uses two different mass units (hydrogen mass and atomic mass unit) | core | `src/hydro/hydro.cpp:528` ... | yes, slightly (Spitzer conductivity by about 2 %, AGN triggering temperatures by 0.8 %) | code trace | [patch](issues/054-inconsistent-mean-molecular-mass.patch) |
| [055](issues/055-my-cluster-input-outdated.md) | The example input my_cluster.input does not run | core | `inputs/cluster/my_cluster.input:93` ... | no | run | [patch](issues/055-my-cluster-input-outdated.patch) |
| [056](issues/056-prolongation-wrong-output-argument.md) | Wrong output argument for the x3 gradient in the min-mod prolongation | core | `src/hydro/prolongation/custom_ops.hpp:117` | no | code trace | [patch](issues/056-prolongation-wrong-output-argument.patch) |
| [057](issues/057-unknown-refinement-type-ignored.md) | Unknown `refinement/type` is silently accepted and disables refinement | core | `src/hydro/hydro.cpp:817` | no | run | [patch](issues/057-unknown-refinement-type-ignored.patch) |
| [058](issues/058-unsupported-solver-combination-message.md) | Unsupported combinations of fluid, Riemann solver and reconstruction abort with `map::at` | core | `src/hydro/hydro.cpp:448` | no | run | [patch](issues/058-unsupported-solver-combination-message.patch) |
| [059](issues/059-cooling_table_upper_end_out_of_bounds.md) | The cooling table lookup reads one entry past the end for temperatures at the upper end of the table | cluster/cooling | `src/hydro/srcterms/tabular_cooling.hpp:154-163` | no in practice (the interpolation weight of the invalid entry is ~1e-12) | run | [patch](issues/059-cooling_table_upper_end_out_of_bounds.patch) |
| [060](issues/060-cooling_time_output_uneven_table.md) | The `cooling_time` output field is wrong (out-of-bounds lookup) for unevenly spaced tables, which Townsend cooling accepts | cluster/cooling | `src/pgen/cluster.cpp:899-917` ... | no for the evolution; the output field is wrong | run | none |
| [061](issues/061-gravity_srcterm_no_default.md) | `gravity_srcterm` is documented as on by default but is a mandatory parameter | cluster/cooling | `src/pgen/cluster.cpp:183-184` ... | no | run | [patch](issues/061-gravity_srcterm_no_default.patch) |
| [062](issues/062-history_counters_multiple_outputs.md) | Clip and stellar-mass history counters are reset by whichever history output is written first, so a second history file only shows zeros | cluster/cooling | `src/pgen/cluster.cpp:300-313` | no for the evolution; history columns only | run | none |
| [063](issues/063-snia_requires_bcg_when_unused.md) | Cluster runs without a BCG abort by default because of SNIA feedback that is not in use | cluster/cooling | `src/pgen/cluster/snia_feedback.cpp:45-46` | no | run | [patch](issues/063-snia_requires_bcg_when_unused.patch) |
| [064](issues/064-townsend_above_table_slope.md) | Townsend cooling extrapolates the last table slope above the table, while the other integrators and the timestep use free-free cooling | cluster/cooling | `src/hydro/srcterms/tabular_cooling.cpp:232` | yes, for gas above the table with the Townsend integrator | run | [patch](issues/064-townsend_above_table_slope.patch) |
| [065](issues/065-agn-bondi-nan-zero-mass.md) | Bondi-like accretion rate is NaN if no mass has been found in the accretion region | cluster/turbulence | `src/pgen/cluster/agn_triggering.cpp:333-359` | no (apart from the first history line) | run | [patch](issues/065-agn-bondi-nan-zero-mass.patch) |
| [066](issues/066-agn-feedback-ceilings-use-stale-prim.md) | AGN feedback velocity and temperature ceilings are applied based on outdated primitives | cluster/turbulence | `src/pgen/cluster/agn_feedback.cpp:380-402` | yes (only with finite vceil/Tceil) | run | [patch](issues/066-agn-feedback-ceilings-use-stale-prim.patch) |
| [067](issues/067-agn-triggering-file-duplicate-lines.md) | The AGN triggering file gets one duplicate line per mesh partition | cluster/turbulence | `src/pgen/cluster/agn_triggering.cpp:492` | no | run | [patch](issues/067-agn-triggering-file-duplicate-lines.patch) |
| [068](issues/068-agn-triggering-params-not-validated.md) | Missing AGN triggering parameters lead to divisions by zero instead of an input error | cluster/turbulence | `src/pgen/cluster/agn_triggering.cpp:56-68` | no | run | [patch](issues/068-agn-triggering-params-not-validated.patch) |
| [069](issues/069-cluster-in-jet-precession-ignored.md) | The example cluster.in sets non-existing jet parameters, so its jet does not precess | cluster/turbulence | `inputs/cluster/cluster.in:163-164` | yes for that input file (jet tilted and precessing instead of along z) | run | [patch](issues/069-cluster-in-jet-precession-ignored.patch) |
| [070](issues/070-docs-cluster-agn-mismatches.md) | AGN section of the cluster docs lists an invalid triggering mode and several formulas that differ from the code | cluster/turbulence | `docs/cluster.md:210-216` ... | no | run | [patch](issues/070-docs-cluster-agn-mismatches.patch) |
| [071](issues/071-tower-fixed-mass-rate-ignored.md) | fixed_mass_rate of the magnetic tower is silently ignored if fixed_field_rate is zero | cluster/turbulence | `src/pgen/cluster/magnetic_tower.cpp:248` | only for runs that set fixed_mass_rate but not fixed_field_rate | run | [patch](issues/071-tower-fixed-mass-rate-ignored.patch) |
| [072](issues/072-tower-power-rk-overinjection.md) | rk2 and rk3 over-inject magnetic tower power while the field builds up from zero | cluster/turbulence | `src/hydro/hydro_driver.cpp:428` ... | yes, if fixed (rk2/rk3 only) | run | none |
| [073](issues/073-turb-b0-zero-nan-field.md) | MHD turbulence with b0=0 or an unknown b_config initializes NaN magnetic fields | cluster/turbulence | `src/pgen/turbulence.cpp:445` | no | run | [patch](issues/073-turb-b0-zero-nan-field.patch) |
| [074](issues/074-turb-correlations-header-split.md) | Header of correlations.csv is split over three lines | cluster/turbulence | `src/pgen/turbulence.cpp:1073` | no | run | [patch](issues/074-turb-correlations-header-split.patch) |
| [075](issues/075-turb-no-forcing-power-nan.md) | Turbulence forcing becomes NaN if kpeak is not set or does not match the modes | cluster/turbulence | `src/pgen/turbulence.cpp:625` | no | run | [patch](issues/075-turb-no-forcing-power-nan.patch) |
| [076](issues/076-cluster-ito-tracers-test-tolerance.md) | The cluster_ito_tracers test relaxes the tolerance for tracer positions but not for the gas fields sampled there, so it fails with another compiler or architecture | gravity/tracers/refinement | `tst/regression/test_suites/cluster_ito_tracers/cluster_ito_tracers.py:21` ... | no (test only) | run | [patch](issues/076-cluster-ito-tracers-test-tolerance.patch) |
| [077](issues/077-grav-phi-zero-in-initial-output.md) | The first output of a run contains `grav_phi = 0` and `grav_rhs = 0` instead of the potential of the initial state | gravity/tracers/refinement | `src/self_gravity/self_gravity_driver.cpp:162-172` | no (only the content of the first output) | run | none |
| [078](issues/078-pressure-gradient-1d-noop.md) | `pressure_gradient` refinement never refines on 1D meshes, without any message | gravity/tracers/refinement | `src/refinement/gradient.cpp:54-56` | yes, for 1D runs with this criterion (refinement starts to work); 2D and 3D unchanged | run | [patch](issues/078-pressure-gradient-1d-noop.patch) |
| [079](issues/079-reference-level-1d-scaling.md) | `SWARM_NAME_reference_level` scales the number of tracers by 4 per level in 1D instead of 2 | gravity/tracers/refinement | `src/particles/particles_utils.hpp:74` | only for such 1D runs | run | [patch](issues/079-reference-level-1d-scaling.patch) |
| [080](issues/080-tracer-derivatives-1d-out-of-bounds.md) | Tracer derivative fields (`div_v`, `rot_v`, gradients) take x2 derivatives on 1D meshes and read other variables' memory | gravity/tracers/refinement | `src/particles/tracers/tracers.hpp:73-74` | only in 1D, where the values are wrong today | run | [patch](issues/080-tracer-derivatives-1d-out-of-bounds.patch) |
| [081](issues/081-user-seed-without-callback.md) | `initial_seed_method = user` calls an empty function if the problem generator sets no seeding callback | gravity/tracers/refinement | `src/particles/tracers/tracers.cpp:670` ... | no | run | [patch](issues/081-user-seed-without-callback.patch) |
| [082](issues/082-velocity-gradient-1d-out-of-bounds.md) | `xyvelocity_gradient` refinement reads out of bounds and crashes on 1D meshes | gravity/tracers/refinement | `src/refinement/gradient.cpp:77-86` | no (2D and 3D unchanged) | run | [patch](issues/082-velocity-gradient-1d-out-of-bounds.patch) |
| [083](issues/083-advection-period.md) | `advection` interprets `tlim` in units of the wrong period unless the flow is along the space diagonal | problem generators | `src/pgen/advection.cpp:59` | yes (`tlim`) for such velocities; no for inputs/advection_3d.in | run | [patch](issues/083-advection-period.patch) |
| [084](issues/084-blast-pbm-row-padding.md) | `blast` rejects valid images whose width is not a multiple of 8, after writing out of bounds | problem generators | `src/pgen/blast.cpp:81` | no | run | [patch](issues/084-blast-pbm-row-padding.patch) |
| [085](issues/085-cloud-refinement-off-by-one.md) | `cloud` refinement criterion includes one ghost cell in x1 and refines asymmetrically | problem generators | `src/pgen/cloud.cpp:264` | slightly (refinement pattern) | run | [patch](issues/085-cloud-refinement-off-by-one.patch) |
| [086](issues/086-cloud-rescale-requires-output-dt.md) | Time rescaling of `cloud` and `shattering` aborts for output blocks without `dt` | problem generators | `src/pgen/cloud.cpp:124` ... | no | run | [patch](issues/086-cloud-rescale-requires-output-dt.patch) |
| [087](issues/087-cpaw-error-not-volume-weighted.md) | `cpaw` error is not weighted by cell volume | problem generators | `src/pgen/cpaw.cpp:150` ... | diagnostic only, and only with refinement | run | [patch](issues/087-cpaw-error-not-volume-weighted.patch) |
| [088](issues/088-field-loop-density-loop.md) | `drat` of `field_loop` sets the density in a sphere instead of in the loop | problem generators | `src/pgen/field_loop.cpp:298` | yes for `drat != 1` in 3D, or in 2D if x3 is not centered at 0 | run | [patch](issues/088-field-loop-density-loop.patch) |
| [089](issues/089-gamma-default-integer-division.md) | Default for `hydro/gamma` in `blast` and `rand_blast` evaluates to 1 | problem generators | `src/pgen/blast.cpp:132` ... | no | code trace | [patch](issues/089-gamma-default-integer-division.patch) |
| [090](issues/090-kh-iprob1-not-implemented.md) | `kh` documents `iprob = 1`, which is not implemented | problem generators | `src/pgen/kh.cpp:14` ... | no | run | [patch](issues/090-kh-iprob1-not-implemented.patch) |
| [091](issues/091-linear-wave-error-file-nx3.md) | `linearwave-errors.dat` contains Nx2 in the Nx3 column for hydro waves | problem generators | `src/pgen/linear_wave.cpp:325` | diagnostic only | run | [patch](issues/091-linear-wave-error-file-nx3.patch) |
| [092](issues/092-linear-wave-flag-unchecked.md) | Invalid `wave_flag` is silently accepted by the linear wave problem generators | problem generators | `src/pgen/linear_wave.cpp:74` ... | no | run | [patch](issues/092-linear-wave-flag-unchecked.patch) |
| [093](issues/093-rand-blast-hello-world.md) | `rand_blast` prints a leftover "Hello world" | problem generators | `src/pgen/rand_blast.cpp:110` ... | no | run | [patch](issues/093-rand-blast-hello-world.patch) |
| [094](issues/094-rand-blast-skips-blasts.md) | `rand_blast` drops blasts if several fall into one timestep | problem generators | `src/pgen/rand_blast.cpp:65` | only if blasts were dropped | run | [patch](issues/094-rand-blast-skips-blasts.patch) |
| [095](issues/095-shattering-box-origin-unchecked.md) | `shattering` accepts unit boxes that are not at the origin but places the clouds for [0,1]^3 | problem generators | `src/pgen/shattering.cpp:49` | no | run | [patch](issues/095-shattering-box-origin-unchecked.patch) |
| [096](issues/096-shattering-input-absolute-path.md) | `inputs/shattering.in` contains an absolute path of a development container | problem generators | `inputs/shattering.in:64` | no | run | [patch](issues/096-shattering-input-absolute-path.patch) |

## Decisions required

No patch, as the intended behavior or design is not clear:
[028](issues/028-agn-triggered-jet-temperature-offset.md), [038](issues/038-relative-tolerance-warm-start.md), [041](issues/041-cloud-oblique-field-is-transverse.md), [060](issues/060-cooling_time_output_uneven_table.md), [062](issues/062-history_counters_multiple_outputs.md), [072](issues/072-tower-power-rk-overinjection.md), [077](issues/077-grav-phi-zero-in-initial-output.md). The options are listed in each file.

Patches that include a choice the maintainers should confirm:

- [001](issues/001-fofc-block-boundary-conservation.md): requires an additional exchange of a single-component field per stage if the correction is enabled
- [020](issues/020-cooling_lambda_units_inverted.md): `lambda_units_cgs` follows the documentation, which inverts its present effect for values other than 1
- [037](issues/037-montecarlo-coarse-fine-second-layer.md): changes a deliberate choice for Monte Carlo tracers at refinement boundaries
- [035](issues/035-ito-tracers-leak-through-reflecting-walls.md): tracers are reflected, alternatively this combination could be rejected
- [034](issues/034-injection-seed-time-units.md) and [033](issues/033-initial-seeding-rng-pool.md): change random draws, i.e., reference data of tests has to be regenerated (see below)
- [054](issues/054-inconsistent-mean-molecular-mass.md): selects the hydrogen mass everywhere (0.8 % change)

## Applying the patches

All patches are relative to 86bb9519 and independent of each other, except for the combinations below.

```
git apply code-review/issues/<id>-<name>.patch     # single issue
git apply code-review/combined.patch               # everything
```

- Need manual merging (adjacent lines): [023](issues/023-stellar_feedback_abort_at_threshold.md) + [024](issues/024-stellar_feedback_stale_prims.md), [043](issues/043-cpaw-error-not-mpi-reduced.md) + [087](issues/087-cpaw-error-not-volume-weighted.md), [048](issues/048-mhd-pgens-no-fluid-check.md) + [049](issues/049-mhd-wave-pgens-1d-2d-heap-corruption.md)
- Merge automatically with `git apply --3way`: [006](issues/006-clips_alfven_ceiling_density_sqrt.md) + [007](issues/007-clips_stale_velocity_after_density_raise.md), [025](issues/025-townsend_unit_slope.md) + [064](issues/064-townsend_above_table_slope.md), [068](issues/068-agn-triggering-params-not-validated.md) + [054](issues/054-inconsistent-mean-molecular-mass.md), [086](issues/086-cloud-rescale-requires-output-dt.md) + [011](issues/011-shattering-restart-loses-rescaled-times.md)
- [001](issues/001-fofc-block-boundary-conservation.md) + [053](issues/053-fofc-vl2-primitives.md) apply without conflict, but **must not be combined as they are**: the flux on both sides of a block boundary has to be calculated from the same primitives. `combined.patch` contains the adjusted version.

## Tests

Host build (GCC 13, Kokkos serial backend, Zen 2, with and without MPI) of all patches combined.

**Regression suite (44 tests, including the extended ones): 30 pass, 5 fail, 9 exceeded the time limit of 1500 s on this machine**

The failures (table) are caused by the reference data, not by the evolution of the gas. The suites that exceeded the limit were
repeated with one job per step (4 ranks each) followed by the unmodified analysis script: `convergence`, `mhd_convergence`,
`aniso_therm_cond_ring_conv`, and `aniso_therm_cond_ring_multid` **pass**. `performance` was not completed. A short comparison (linear wave, 128x64x64,
VL2+PLM, hydro and MHD, FOFC disabled) shows the same speed as HEAD within 0.5 %.

| Test | HEAD (this machine) | All patches | All patches except the two that change random draws |
|---|---|---|---|
| `turbulence` (serial/MPI) | fails (MPI, serial not run) | fails | fails exactly like HEAD (MPI) |
| `cluster_tracers` | passes | fails (new random draws) | passes |
| `cluster_tracers_rkl2` | passes | fails (new random draws) | passes |
| `cluster_ito_tracers` | fails | fails (new random draws) | passes |

- The two patches are [033](issues/033-initial-seeding-rng-pool.md) (affects `turbulence`) and [034](issues/034-injection-seed-time-units.md) (affects the others). The reference data (`ref_data.pkl`) of these tests has to be regenerated if they are accepted. This is not part of the patches.
- `turbulence` fails at HEAD independent of the patches, as the reference tracer positions depend on the hardware (see [033](issues/033-initial-seeding-rng-pool.md)), and the total energy differs by 2 ULP with a limit of 1. The final gas state with all patches is bitwise identical to HEAD (MPI).
- The suite ran on the combined tree without three small patches that were added later ([017](issues/017-stellar-feedback-keeps-passive-scalars.md), [055](issues/055-my-cluster-input-outdated.md), [076](issues/076-cluster-ito-tracers-test-tolerance.md)) and one typo in an input file. These were tested individually, in the last column of the table, and in the repeated suites.

**Other checks**

- Each patch on its own: applies to HEAD, passes clang-format, and all changed source files compile. This does not mean that the full suite was run for each patch.
- `combined.patch` applies to HEAD, passes clang-format, and does not add compiler warnings. Black and cpplint were not run (not installed).
- The two critical issues, six of the nine high severity ones, and several others were reproduced a second time, independent of the original finding, and rechecked with the combined patches. See "Independent verification" in the individual files.
- 19 example inputs ran for a few cycles at low resolution with sanitizers and Kokkos bounds checks without a report (all problem generators, but none of the cluster inputs).

## Not covered

- **GPUs**: nothing was compiled with nvcc or hip, or run on a device. Patches that change kernels should be built for a GPU before merging, in particular [010](issues/010-tower-power-uses-analytic-field.md) (nested lambda).
- New regression tests, `CHANGELOG.md` entries and regenerated reference data. According to AGENTS.md, these are needed before merging.
- Performance at scale of the patches. The FOFC patch adds communication.
- Production scale runs, and more than 4 MPI ranks.
- The dependencies, except for the Parthenon functions involved in the restart problem.
- A few algorithms could not be compared with the original publication, e.g., Cadiou et al. (2019) for Monte Carlo tracers and the table of positions in `rand_blast`.
