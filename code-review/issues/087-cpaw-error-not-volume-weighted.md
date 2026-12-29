# 087: `cpaw` error is not weighted by cell volume
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cpaw.cpp:150, src/pgen/cpaw.cpp:182
- Affects: `cpaw` with `compute_error = true` and mesh refinement
- Changes results: diagnostic only, and only with refinement
- Patch: [087-cpaw-error-not-volume-weighted.patch](087-cpaw-error-not-volume-weighted.patch)

## Problem
The error is the sum over cells divided by the number of cells. With refinement, refined regions are weighted by a factor of 8 per level (3D). The linear wave problem generators weight by cell volume.

## Impact
The reported L1 norm depends on the refinement structure.

## Evidence
32x16x16 cells, 8^3 blocks and one statically refined region, 20 cycles: RMS error 1.716316e-01 (HEAD) and 1.708787e-01 (patched). Uniform mesh: 1.706992e-02 before and after.

## Fix
Weight by `CellVolume` and normalize by the volume of the domain, like in the linear wave problem generators.
