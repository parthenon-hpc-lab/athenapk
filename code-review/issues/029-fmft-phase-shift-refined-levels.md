# 029: Few-modes Fourier fields are shifted on refined levels and thus discontinuous at level boundaries
- Severity: Medium
- Status: Confirmed (run)
- Location: src/utils/few_modes_ft.cpp:206,220,234
- Affects: Driven turbulence with SMR/AMR; cluster initial velocity and magnetic field perturbations with refinement
- Changes results: yes (only meshes with refinement; mainly the refined blocks, root blocks only through the global normalization)
- Patch: [029-fmft-phase-shift-refined-levels.patch](029-fmft-phase-shift-refined-levels.patch)

## Problem
The phase is `2 pi k gi / gnx` with the integer cell index `gi` at the level of the block. Cell centers are at (gi + 0.5)/gnx, so the field is effectively evaluated half a cell off. This is an irrelevant global translation on a uniform grid, but the shift depends on the cell size: relative to the root grid, level l is shifted by 0.5 (1 - 2^-l) dx_root.

## Impact
The field jumps at each level boundary (up to half a root cell). The relative error is about 2 pi |k| 0.5 (1 - 2^-l) / N_root. The cluster vector potential is affected as well, so that the initial B field is inconsistent between levels.

## Evidence
turbulence.in on a 32^3 root grid with two static levels. The known modes are fitted to `acc` on root blocks and the residual is calculated on each level (repro.py), rms(residual)/rms(acc), three components:

| level | before | after |
|---|---|---|
| root | <1.2e-14 | <1.3e-14 |
| 1 | 0.10 - 0.12 | <1.2e-14 |
| 2 | 0.19 - 0.27 | <1.4e-14 |

Also checked with the fix: AMR run with remeshing on 3 ranks, and a restart of it on 1 rank, give the expected modes/same history.

## Fix
Add the level dependent offset 0.5 - 0.5 * 2^l to the logical index, which is zero on the root level so that uniform grid results (and the turbulence reference data) are unaffected.
