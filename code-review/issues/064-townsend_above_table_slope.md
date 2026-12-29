# 064: Townsend cooling extrapolates the last table slope above the table, while the other integrators and the timestep use free-free cooling
- Severity: Low
- Status: Confirmed (run)
- Location: src/hydro/srcterms/tabular_cooling.cpp:232, 570-581 (compare tabular_cooling.hpp:143-149)
- Affects: `cooling/integrator = townsend` with gas hotter than the table (1e8 K for the Gnat-Sternberg, 1.4e8 K for the Schure tables)
- Changes results: yes, for gas above the table with the Townsend integrator
- Patch: [064-townsend_above_table_slope.patch](064-townsend_above_table_slope.patch)

## Problem
`CoolingTableObj::DeDt` (rk12, rk45, cooling timestep, `cooling_time` output) uses Lambda ~ T^0.5 above the table. `TownsendSrcTerm` uses the slope of the last interval for all higher temperatures (0.08 for GS 1Z, 0.065 for GS 2Z, 0.41 for Schure 1Z). The difference is not documented.

## Impact
At 1e10 K with GS 1Z, Townsend cooling is 6.8 times too slow relative to the other integrators. Such gas has long cooling times, so the dynamical effect is usually small.

## Evidence
GS 1Z, uniform gas at 1e10 K, 5 cycles at cooling/cfl=1e-2, dT/T:
```
HEAD townsend -7.2147e-03    patched townsend -4.88899e-02    HEAD rk45 -4.88899e-02
```
`cluster_tabular_cooling` passes with the patch.

## Fix
Add one more interval with slope 0.5 starting at the last table entry. Conflicts textually with `townsend_unit_slope.patch`; if combined, keep the slope loop at `n_bins - 1`. Alternative: only document the difference.
