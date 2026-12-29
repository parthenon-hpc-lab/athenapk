# 026: Removing accreted gas does not remove passive scalars, so the AGN tracer concentration grows above one
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cluster/agn_triggering.cpp:189 and :309 (helper in src/pgen/cluster/cluster_utils.hpp:40)
- Affects: AGN triggering with mass removal (default) and hydro/nscalars > 0, i.e. in particular agn_feedback/enable_tracer=true
- Changes results: yes (only the passive scalars; gas is unchanged)
- Patch: [026-agn-accretion-keeps-passive-scalars.patch](026-agn-accretion-keeps-passive-scalars.patch)

## Problem
`AddDensityToConsAtFixedVelTemp()` reduces density, momentum and energy of the cell, but `cons(nhydro...)` (scalar density) is not touched. The following ConsToPrim then calculates `prim = cons/rho` with the reduced density.

## Impact
The scalar concentration in the accretion region grows by 1/(1 - dt/t_acc) per cycle for cold gas (similarly for Bondi) and exceeds 1. The accreted tracer mass stays on the grid, which biases the AGN tracer mass and thresholds such as reductions/agn_tracer_thresh.

## Evidence
agn_triggering.in with riemann=none, nscalars=1, enable_tracer=true, a precessing kinetic jet inside the accretion region (radius/thickness 0.004, offset 0) and COLD_GAS triggering, 10 cycles: maximum concentration 2.0908 before and 1.0000 after the fix; density range and maximum temperature are identical. With all patches of this area applied together, the suites cluster_magnetic_tower, cluster_agn_triggering, cluster_hydro_agn_feedback and cluster_tracers pass (serial).

## Fix
Remove the scalars at fixed concentration in both accretion kernels. The same helper is used with the same omission in stellar_feedback.cpp:159 (not part of this patch/area). Extending the helper itself would cover all three callers.
