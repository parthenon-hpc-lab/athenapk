# 039: Self-gravity with mean subtraction aborts on the first solve for (nearly) uniform density because round-off in `rho - mean` is handed to BiCGSTAB

- Severity: Medium
- Status: Confirmed (run)
- Location: src/self_gravity/self_gravity_driver.cpp:86 (`SolvePoisson`), src/self_gravity/self_gravity.cpp:405 (`FillPoissonRHS`)
- Affects: self-gravity with `use_swindle = true` (mandatory on periodic meshes) started from a uniform density, e.g. driven turbulence, Jeans tests with `amp = 0`
- Changes results: no for runs that work today with a source above the tolerance (jeans output is identical); potentials whose whole source is below `absolute_residual_tolerance` become exactly 0
- Patch: [039-uniform-density-swindle-aborts.patch](039-uniform-density-swindle-aborts.patch)

## Problem
docs/self_gravity.md promises: "If the assembled source is zero throughout the mesh, AthenaPK sets the
potential to zero and skips BiCGSTAB. This can occur for uniform density with mean subtraction."
The code only takes this path for an exactly vanishing norm:

    if (rhs_norm_squared == 0.0) return ClearPotential(pmesh, solver);

`rhs = four_pi_G * (rho - grav_mean_rho)`, and `grav_mean_rho = total_mass / total_volume` is a
floating-point sum. It equals the uniform `rho` bit by bit only for special values (1.0, 3.0). For
0.1, 0.3, 0.7, 1.1 ... every cell gets the same ~1e-15 residue. This is a constant source, which is
exactly the null space of the periodic operator. Parthenon's BiCGSTAB does not test the initial
residual before iterating, so it divides by ~0, produces NaN and AthenaPK aborts, although the
initial residual was 5 orders of magnitude below the absolute tolerance.

## Impact
`inputs/turbulence.in` + self-gravity works with `rho0 = 1.0` and dies in cycle 0 with `rho0 = 0.1`,
`0.3` or `1.1`. The message ("failed to converge ... residual = nan, required residual < 1e-10
(initial RMS residual = 6e-15)") does not point to the cause.

## Evidence
Commands (turbulence.in at 16^3, one block, documented tolerances abs 1e-10 / rel 1e-6): see
`039-uniform-density-swindle-aborts.repro.sh`.

    HEAD   rho0=1.0  exit 0
           rho0=0.1  exit 134  Final RMS residual = nan, required < 1e-10 (initial = 6.00908e-15)
           rho0=0.3  exit 134  Final RMS residual = nan, required < 1e-10 (initial = 2.31482e-14)
           rho0=1.1  exit 134  Final RMS residual = nan, required < 1e-10 (initial = 2.53131e-14)
    patch  all exit 0, 5 cycles

    jeans.in, amp=0, rho0 = 0.1, 0.3, 0.7, 1.1, 1e-3:  HEAD exit 134 for all, patch exit 0 for all
    jeans.in with amp=1e-4, 20 cycles: prim and grav_phi identical (h5diff) before and after

With the patch the existing jeans_multigrid and gravity_slab suites pass (serial).

## Fix
The residual of phi = 0 is the source, so if its RMS is below `absolute_residual_tolerance`, phi = 0
already satisfies the documented convergence criterion. The patch uses it and skips the solver.

Not covered: with only a relative tolerance (`absolute_residual_tolerance = 0`), or if 4 pi G rho is so
large in code units that the round-off exceeds the absolute tolerance, the run still aborts. See
[038](038-relative-tolerance-warm-start.md). A regression case with a non-representable uniform density
(e.g. `problem/jeans/amp=0 problem/jeans/rho0=0.1`) would be useful.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: jeans.in with amp = 0 and rho0 = 0.1 and 1.1 aborts at HEAD and runs with the patches.
