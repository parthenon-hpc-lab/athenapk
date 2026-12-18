# Standard problem generators

Select a generator with `problem_id` in the `<job>` block. The tables describe the
shipped input configurations and suggest a diagnostic to inspect. Use the
[output guide](user/outputs.md) to enable a snapshot or history stream if the deck
does not already write it.

## Hydrodynamics and mesh tests

| `problem_id` | Input deck | Setup and diagnostic |
| --- | --- | --- |
| `sod` | [sod.in](../inputs/sod.in) | 1D shock tube. Plot the density profile using the [quickstart](start/sod.md). |
| `linear_wave` | [linear_wave1d.in](../inputs/linear_wave1d.in), [linear_wave3d.in](../inputs/linear_wave3d.in) | Small hydrodynamic waves. Compare errors in `linearwave-errors.dat` with `compute_error=true`. |
| `advection` | [advection_3d.in](../inputs/advection_3d.in) | 3D advection with AMR. Compare the transported density profile and mesh refinement. |
| `blast` | [blast_3d_amr.in](../inputs/blast_3d_amr.in), [blast_image.in](../inputs/blast_image.in) | 3D spherical blast or 2D blast with image-based density. Plot a density or pressure slice and inspect the refined blocks. For the image deck, set `problem/blast/input_image` to the path of the [included PBM image](../inputs/parthenon_athena.pbm). |
| `kh` | [kh-shear-lecoanet_2d.in](../inputs/kh-shear-lecoanet_2d.in) | 2D Kelvin–Helmholtz instability. Plot vorticity to track the roll-up of the shear layers. |
| `lw_implode` | [lw_implode.in](../inputs/lw_implode.in) | 2D square implosion. Inspect the density pattern and its symmetry across the diagonal. |

## MHD and diffusion tests

| `problem_id` | Input deck | Setup and diagnostic |
| --- | --- | --- |
| `linear_wave_mhd` | [linear_wave3d.in](../inputs/linear_wave3d.in) with [MHD regression overrides](../tst/regression/test_suites/mhd_convergence/mhd_convergence.py) | 3D linear MHD waves. The regression selects the MHD generator, fluid, and wave mode, then checks convergence using `linearwave-errors.dat`. |
| `cpaw` | [cpaw.in](../inputs/cpaw.in) | 3D circularly polarized Alfvén wave. Inspect `cpaw-errors.dat` with `compute_error=true`. |
| `field_loop` | [field_loop.in](../inputs/field_loop.in) | 2D advection of a magnetic field loop. Plot magnetic energy density or follow its integral in the history file. |
| `orszag_tang` | [orszag_tang.in](../inputs/orszag_tang.in) | 2D Orszag–Tang vortex. Plot density to see shock formation in the MHD flow. |
| `diffusion` | [diffusion.in](../inputs/diffusion.in) | 2D anisotropic thermal diffusion along a magnetic ring. Inspect how the thermal perturbation spreads around the ring. |

## Clouds, turbulence, and clusters

| `problem_id` | Input deck | Setup and diagnostic |
| --- | --- | --- |
| `cloud` | [cloud.in](../inputs/cloud.in) | 3D cloud in a wind with AMR. Compare density slices and follow the cloud material. The shipped deck uses hydro and leaves cooling disabled. |
| `shattering` | [shattering.in](../inputs/shattering.in) | 3D radiatively cooling clouds with HDF5 checkpoints. Set `cooling/table_filename` to the path of the [bundled table](../inputs/cooling_tables/schure.cooling_1.0Z) for your checkout. Inspect the temperature and density distribution as the clouds fragment. |
| `turbulence` | [turbulence.in](../inputs/turbulence.in), [turb_with_tracers.in](../inputs/turb_with_tracers.in) | 3D driven MHD or driven hydro with tracers. Plot kinetic and magnetic energies for the MHD run, or inspect tracer positions for the hydro variant. See [driven turbulence](turbulence.md). |
| `rand_blast` | [rand_blast.in](../inputs/rand_blast.in) | 3D MHD with randomly placed blast events. Inspect pressure slices and the energy history. |
| `cluster` | [cluster.in](../inputs/cluster/cluster.in), [hydro_agn_feedback.in](../inputs/cluster/hydro_agn_feedback.in), [hydro_agn_feedback_tracers.in](../inputs/cluster/hydro_agn_feedback_tracers.in) | 3D idealized clusters with hydro or MHD, AGN feedback, and optional tracers. Inspect the gas profiles, feedback history, or particle trajectories. See the [cluster setup guide](cluster.md). |

Other `cluster` decks exercise [hydrostatic equilibrium](../inputs/cluster/hse.in),
[cooling](../inputs/cluster/cooling.in), [AGN triggering](../inputs/cluster/agn_triggering.in),
and the [magnetic tower](../inputs/cluster/magnetic_tower.in).

## Self-gravity tests

| `problem_id` | Input deck | Setup and diagnostic |
| --- | --- | --- |
| `jeans` | [jeans.in](../inputs/jeans.in) | A planar density perturbation in a 3D periodic domain. Compare the kinetic-energy history for growing or oscillating modes. |
| `gravity_slab` | [gravity_slab.in](../inputs/gravity_slab.in) | A planar sinusoidal slab in a 3D domain. Compare the numerical potential profile to the analytic solution. |
| `collapse_be` | [collapse_be.in](../inputs/collapse_be.in) | 3D Bonnor–Ebert sphere collapse with Jeans-length refinement. Track the central density and refined regions. |

See the [self-gravity guide](self_gravity.md#example-problems) for the controls and
the [validation record](plan_histories/164_self_gravity.md) for the comparisons.

## Multi cloud shattering (`job/problem_id=shattering`)

This problem generator implements the basic multi cloud shattering setup
following [Gronke & Oh 2020](https://doi.org/10.1093/mnrasl/slaa033).

The initial conditions are currently hardcoded to a unit cube (though
physical dimensions have to be assigned via units) with initially
unit density (in code units) for the hot phase.

In addition to specifying units, the problem generator can be configured via

```
<problem/shattering>
chi_i = 100        # initial overdensity
T_cloud = 4e5      # initial temperature
#reset_times = true # set by default
```

which sets initial overdensity and temperature of the clouds, which
are initialized in pressure equilibrium with the hot phase.
By default, following the paper the simulation times
(i.e., `tlim` and the `dt` for outputs) are rescaled with respect to
the relevant dynamical timescale (e.g., cooling timescales or sound crossing timescale),
which is also reported on terminal upon simulation startup.

Moreover, following details are currently hardcoded (following the choices in
the paper), but can easily be modified in the code when needed:
- the individual cloud radii are fixed to 0.125 (i.e., 1/8 of the box)
- four clouds are seeded at positions  `{0.5, 0.5, 0.5}, {0.45, 0.5, 0.55}, {0.5, 0.47, 0.42}, {0.53, 0.56, 0.5}`
- initial perturbations use a normal distribution with standard deviation of 0.01
