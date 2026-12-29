# 025: Townsend cooling breaks for table intervals with power-law slope 1: it aborts, or loses all accuracy and can heat the gas
- Severity: Medium
- Status: Confirmed (run)
- Location: src/hydro/srcterms/tabular_cooling.cpp:247-248 (also 255-259, 578-581, 595-599)
- Affects: `cooling/integrator = townsend` with any table containing a slope of 1; of the shipped tables, `gnat-sternberg.cooling_2Z` (interval log T = 4.90-4.92)
- Changes results: yes, only for tables with such an interval
- Patch: [025-townsend_unit_slope.patch](025-townsend_unit_slope.patch)

## Problem
The temporal evolution function contains (x^(alpha-1) - 1)/(alpha-1). The code guards only against alpha being exactly 1.0. In practice alpha comes from log10 differences and is 1 up to round-off (5e-13 with the cluster units, -2e-13 with others, exactly 0 in cgs). For |alpha-1| ~ 1e-13 the expression is pure cancellation error: its relative resolution is about 2e-16/|alpha-1|.

## Impact
Depending on the code units, the same table either aborts at startup or runs with wrong cooling for gas at 7.9e4-8.3e4 K. For small steps the temperature is quantised at about 5e-5, so the gas does not cool and can heat.

## Evidence
GS 2Z table, uniform gas:
```
cgs units:      HEAD rc=134 "Need to implement special case for Townsend piecewise fits."; patched rc=0
cluster units, T0=8.1e4 K, 20 cycles, dT/T:
cooling/cfl   HEAD townsend   patched townsend   HEAD rk45 (reference)
1e-5          +4.5856e-05     -1.99953e-04       -1.99980e-04
1e-4          +4.5856e-05     -1.99803e-03       -1.99800e-03
1e-3          -2.0491e-02     -1.98014e-02       -1.98013e-02
```
`cluster_tabular_cooling` passes with the patch.

## Fix
Shift alpha to 1 + sqrt(epsilon) if it is closer to 1 than that; this changes the rate within an interval by a relative 1e-9 and keeps the cancellation error at about 1e-7. Alternative: implement the logarithmic special case in all three places. Conflicts textually with `townsend_above_table_slope.patch`.
