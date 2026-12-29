# 060: The `cooling_time` output field is wrong (out-of-bounds lookup) for unevenly spaced tables, which Townsend cooling accepts
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cluster.cpp:899-917, src/hydro/srcterms/tabular_cooling.cpp:175-179
- Affects: cluster runs with `integrator = townsend`, `cooling/cfl <= 0` and an unevenly spaced table (e.g., the Gnat-Sternberg tables from before PR 185)
- Changes results: no for the evolution; the output field is wrong
- Patch: none (see Fix)

## Problem
The even-spacing check is deliberately skipped for Townsend with `cfl <= 0`, since `DeDt` is then not needed for the evolution. But the cluster `UserWorkBeforeOutput` always calls `DeDt` to fill `cooling_time`, and `DeDt` computes the index from the first spacing only.

## Impact
The output `cooling_time` uses the wrong table entries or memory past the table, silently.

## Evidence
cooling.in with `060-cooling_time_output_uneven_table.repro.cooling`, `integrator=townsend cfl=-1`, `variables=prim,cooling_time`, T=10^6.6 K:
```
cooling_time in output: 1.09e-30   exact: 1.94e-02 (code units)
```
A build instrumented with a check `i_temp + 1 < n_temp_` aborts at this lookup.

## Fix
No patch, since this needs a decision: (a) always require even spacing (simplest; `scripts/generate_uniform_cooling_table.py` exists), (b) make `DeDt` search the table, or (c) not register `cooling_time` for uneven tables.
