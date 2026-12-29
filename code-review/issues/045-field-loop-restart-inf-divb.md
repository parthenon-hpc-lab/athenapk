# 045: `UserRelDivB` history output of `field_loop` is infinite after a restart
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/field_loop.cpp:132, src/pgen/field_loop.cpp:72
- Affects: restarted `field_loop` runs with history output
- Changes results: diagnostic only
- Patch: [045-field-loop-restart-inf-divb.patch](045-field-loop-restart-inf-divb.patch)

## Problem
The normalization `B0_` is a global that is initialized with 0 and only set in the `ProblemGenerator` (`B0_ = amp;`), which is not called for restarts. `RelDivBHst` divides by it.

## Impact
The `UserRelDivB` column is `inf` (or `nan` for div B = 0) for all rows written after a restart.

## Evidence
`-i inputs/field_loop.in` (32x16 cells, restart output after 10 cycles), restart with `-r`, last column of the hst file at t = 6.26710e-02:

- original run: 1.22546e-01
- restart, HEAD: inf
- restart, patched: 1.22546e-01

## Fix
Set `B0_` in `ProblemInitPackageData`, which is called for new and restarted runs.
