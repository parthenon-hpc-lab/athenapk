# 023: Stellar feedback aborts the run if a cold cell sits exactly at the density threshold
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cluster/stellar_feedback.cpp:144-147, 155, 163-165
- Affects: runs with stellar feedback; the kernel itself sets converted cells to exactly the threshold density
- Changes results: no (only avoids the abort, or a conversion of a round-off amount of mass)
- Patch: [023-stellar_feedback_abort_at_threshold.patch](023-stellar_feedback_abort_at_threshold.patch)

## Problem
The test is `if (number_density < number_density_threshold) return;`, so equality continues. Then `cell_delta_rho = number_density_threshold * mbar - prim(IDN)` is zero (or, by round-off, positive), and `PARTHENON_REQUIRE(cell_delta_energy_density > 0.0, "Sanity check failed...")` kills the run.

## Impact
Feedback leaves cells at rho = threshold*mbar. If such a cell is still or again below the temperature threshold with unchanged density (static or symmetric regions, low efficiency), the next call aborts. In a turbulent run exact equality is rare, but the failure is fatal.

## Evidence
Before/after driver: `../repro/verify_all.repro.sh` (section "stellar threshold"); binaries are pristine HEAD and HEAD + this patch only.
Uniform gas, threshold = 0.5/mbar, efficiency 1e-20, high temperature threshold:
```
HEAD:    cycle 1 converts 4.0 mass units, cycle 2: rc=134 "Sanity check failed. Added thermal energy should be positive."
patched: rc=0, 5 cycles, 4.0 converted in cycle 1 and 0 afterwards
```
(threshold = 0.3/mbar does not abort at HEAD but converts 1.7e-16 of mass each cycle; whether it aborts depends on rounding.)

## Fix
Compare mass densities with `<=`, using the same product as `cell_delta_rho`, which guarantees a negative delta. Conflicts textually with `stellar_feedback_stale_prims.patch`.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: before/after behavior reproduced.
