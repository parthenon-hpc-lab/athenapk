# 059: The cooling table lookup reads one entry past the end for temperatures at the upper end of the table
- Severity: Low
- Status: Confirmed (run)
- Location: src/hydro/srcterms/tabular_cooling.hpp:154-163
- Affects: tables whose first spacing rounds below the nominal value, e.g., all Gnat-Sternberg tables at T = 1e8 K; includes gas held at a temperature ceiling of 1e8 K
- Changes results: no in practice (the interpolation weight of the invalid entry is ~1e-12)
- Patch: [059-cooling_table_upper_end_out_of_bounds.patch](059-cooling_table_upper_end_out_of_bounds.patch)

## Problem
`i_temp = (log_temp - log_temp_start_) / d_log_temp_` reaches `n_temp_ - 1` if `log_temp` equals `log_temp_final_` (or is within ~1e-13 of it), because `d_log_temp_` = 4.02 - 4.00 = 0.01999999999999957. `log_lambdas_(i_temp + 1)` is then out of bounds. The `PARTHENON_REQUIRE` below it also has no round-off margin (no failure was found for the shipped tables).

## Impact
An abort with Kokkos bounds checks. Without them, an arbitrary value enters with a tiny weight, which matters only if it is NaN/Inf.

## Evidence
Shared bounds-check binary, cooling.in with gnat-sternberg.cooling_1Z, rho=1, pres=1.4559521067366243 (T = 1e8 K):
```
Kokkos::View ERROR: out of bounds access label=("log_lambdas_") with indices [201] but extents [201]
```
The same input with schure.cooling_1.0Z is fine. The patch was not run in a bounds-check build; it limits the index to n_temp-2 by construction, and `cluster_tabular_cooling` passes.

## Fix
Limit the index to the last interval and give the consistency check a margin of 1e-6 intervals.
