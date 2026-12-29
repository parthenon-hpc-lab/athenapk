# 051: `calc_dt_hyp = false` with MHD divides by a vanishing cleaning speed and aborts
- Severity: Low
- Status: Confirmed (run)
- Location: src/hydro/hydro.cpp:143, src/hydro/hydro.cpp:408
- Affects: `hydro/calc_dt_hyp = false` (documented debugging option) with `fluid = glmmhd`
- Changes results: no
- Patch: [051-calc-dt-hyp-false-with-mhd.patch](051-calc-dt-hyp-false-with-mhd.patch)

## Problem
The cleaning speed is c_h = cfl * mindx / dt_hyp. Without the calculation of the hyperbolic timestep, dt_hyp keeps its initial value (the largest double), so c_h is effectively 0, and the interface state of the GLM subsystem contains 0.5 / c_h.

## Impact
NaN fluxes and an abort in the first cycle with a misleading message on negative pressure.

## Evidence
`athenaPK -i inputs/field_loop.in parthenon/mesh/nx3=1 parthenon/meshblock/nx3=1 hydro/max_dt=0.001 parthenon/time/nlim=5`: completes; with `hydro/calc_dt_hyp=false` in addition: aborts in the first cycle ("Got negative pressure").

## Fix
Fail explicitly with a clear message for this combination. Alternatively, c_h could be calculated from the actual dt.
