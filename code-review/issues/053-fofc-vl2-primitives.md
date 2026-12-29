# 053: First-order flux correction uses the half-step primitives for the full step of VL2
- Severity: Low
- Status: Confirmed (code trace)
- Location: src/hydro/hydro.cpp:1299, src/hydro/hydro_driver.cpp:523
- Affects: `first_order_flux_correct = true` with the `vl2` integrator
- Changes results: yes, in corrected cells of VL2 runs
- Patch: [053-fofc-vl2-primitives.patch](053-fofc-vl2-primitives.patch)

## Problem
The second stage of VL2 calculates u^(n+1) = u^n + dt L(prim). The positivity argument for the first-order fallback requires a forward Euler step, i.e., fluxes calculated from the primitives at t^n. This is what the original implementation (8e3c675d, 2021) did, including a comment explaining it, and why the driver copies `prim` to `u1` if FOFC is enabled.

Commit ea838bf6 ("Add initial pertubation for cluster pgen", #67) changed the source of the primitives from `u1` to `u0` and removed the comment. The driver still does the now unused copy, and its comment ("First order flux correction needs the original prim variables") does not match the code anymore. The change is correct for RK2 and RK3, whose later stages are Euler steps starting from u0.

## Impact
For VL2, the LLF fluxes are calculated from the half-step state, i.e., the correction is not guaranteed to result in a positive density and pressure. This would show up as a more frequent use of the floors. In addition, there is an unnecessary deep copy of all primitives in every cycle with RK2 and RK3.

## Evidence
Commit history as described (`git show ea838bf6 -- src/hydro/hydro.cpp`).

The practical effect is small in the tests: four 2D blast waves (setup as in [001](001-fofc-block-boundary-conservation.md), one 64x64 block, 150 cycles) require 30 corrections using `u0` and 24 using `u1`. In both cases no cell was left for the floors. A case in which the current version fails, but the original one does not, was **not** found.

## Fix
Use the primitives in `u1` for stages that start from `u1` only (`gam0 == 0`), and those in `u0` otherwise. For the first stage, both are identical.

**To decide:** if the change in ea838bf6 was intended for VL2, too, the alternative is to remove the copy in hydro_driver.cpp:523. If combined with [001](001-fofc-block-boundary-conservation.md), `ApplyNeighborFluxCorrect` has to use the same primitives (otherwise the fluxes on shared faces differ again).
