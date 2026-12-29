# 019: The agn_extent history variable is the radius of the last tracer cell visited, not the maximum, and is NaN if there is none
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cluster/cluster_reductions.cpp:90-96
- Affects: runs with `problem/cluster/reductions/agn_tracer_thresh >= 0`
- Changes results: no for the evolution; yes for the `agn_extent` history column
- Patch: [019-agn_extent_not_a_maximum.patch](019-agn_extent_not_a_maximum.patch)

## Problem
```c++
if (cons(nhydro,..) / cons(IDN,..) > tracer_thresh && r2 > max_r2) {
  max_r2_team = r2;
```
`max_r2` is the captured initial value (0), not the running maximum `max_r2_team`, so each matching cell overwrites the previous one. In addition `Kokkos::Max` returns its identity (-DBL_MAX) if no cell matches, and `sqrt` of that is NaN.

## Impact
The extent is underestimated by an amount that depends on loop order, blocks and thread/team layout. Until a rank holds tracer above the threshold it contributes NaN to an MPI_MAX, whose result is then implementation dependent.

## Evidence
Before/after driver: `../repro/verify_all.repro.sh` (section "extent"); binaries are pristine HEAD and HEAD + this patch only. `019-agn_extent_not_a_maximum.repro.py` recomputes the extent from the output files.
hydro_agn_feedback.in with the tracer enabled, threshold 0.5:
```
cycle   HEAD         patched      from HDF5 output (true)
0       -nan         0            0 (no tracer)
1       2.68226e-02  2.81981e-02  2.819815e-02
2       2.72067e-02  2.82198e-02  2.821978e-02
```
Same numbers with 1 and 3 MPI ranks.

## Fix
Compare with the thread-local maximum and clamp the result at 0.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: before/after behavior reproduced.
