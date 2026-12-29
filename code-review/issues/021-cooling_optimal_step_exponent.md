# 021: The adaptive cooling subcycler uses the inverse of the correct step-size exponent, causing up to ~15 times more RK steps than needed
- Severity: Medium
- Status: Confirmed (run)
- Location: src/hydro/srcterms/tabular_cooling.hpp:50, 84
- Affects: `cooling/integrator = rk12` (default) and `rk45`
- Changes results: yes, at the level of the integration tolerance
- Patch: [021-cooling_optimal_step_exponent.patch](021-cooling_optimal_step_exponent.patch)

## Problem
For an embedded pair with local error proportional to h^2 (rk12) or h^5 (rk45) the new step is h*(tol/err)^(1/2) or h*(tol/err)^(1/5). The code uses `pow(tol / err, 2)` and `pow(tol / err, 5)`.

## Impact
A rejected step is shrunk far too much, usually straight to dt/max_iter, and an accepted one grows far too much, so the next attempt is rejected again. The tolerance is still honoured (except at the minimum step, as before), so this is mostly wasted work.

## Evidence
`python3 021-cooling_optimal_step_exponent.repro.py` (replica of the kernel, Schure table, mean RK attempts per cell):
```
                         HEAD   patched
rk12 tol 1e-8 dt/tcool=1e-3   98.3   6.55
rk12 tol 1e-8 dt/tcool=1e-2   190    50.9
rk45 tol 1e-8 dt/tcool=0.1    99.9   13.4
rk45 tol 1e-5 dt/tcool=0.5    116    15.2
```
AthenaPK, cooling.in, 32^3, 10 cycles, zone-cycles/s (single runs on a shared machine, so indicative):
```
rk12 cfl=1e-3: 2.54e4 -> 2.18e5     rk45 cfl=1e-1: 8.61e3 -> 5.22e4
rk12 cfl=1e-1: 2.16e4 -> 1.83e4     rk45 cfl=1e-3: 4.33e5 -> 4.30e5
```
Temperatures after 10 cycles agree to better than 1e-5 relative. `cluster_tabular_cooling` passes with the patch.

## Fix
Use exponents 1/2 and 1/5. Separate observation, not changed: with the defaults (d_e_tol=1e-8, max_iter=100) and cooling/cfl=0.1, rk12 runs at the minimum step for ~97% of steps, i.e., the requested tolerance is silently not met (actual error of dT about 4e-6).
