# 091: `linearwave-errors.dat` contains Nx2 in the Nx3 column for hydro waves
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/linear_wave.cpp:325
- Affects: `linear_wave` with `compute_error = true`
- Changes results: diagnostic only
- Patch: [091-linear-wave-error-file-nx3.patch](091-linear-wave-error-file-nx3.patch)

## Problem
`mesh_size.nx(X2DIR)` is written twice. `linear_wave_mhd.cpp` writes `nx(X3DIR)`.

## Impact
Wrong resolution in the third column if nx2 != nx3, e.g., for all 2D runs.

## Evidence
32x16x8 cells: HEAD writes `32  16  16`, patched `32  16  8`. The tests use columns 0 and 4 only.

## Fix
Use `X3DIR`.
