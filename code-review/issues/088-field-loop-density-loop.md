# 088: `drat` of `field_loop` sets the density in a sphere instead of in the loop
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/field_loop.cpp:298
- Affects: `field_loop` with `drat != 1` (default 1)
- Changes results: yes for `drat != 1` in 3D, or in 2D if x3 is not centered at 0
- Patch: [088-field-loop-density-loop.patch](088-field-loop-density-loop.patch)

## Problem
`drat` is documented as "density ratio in loop", but the density is set for x1^2 + x2^2 + x3^2 < rad^2 for all `iprob`. The loops of `iprob` 1 to 4 are cylinders. This is inherited from Athena++.

## Impact
In 3D the density contrast is a sphere within the cylindrical loop. In 2D there's no density contrast at all if |x3| of the single layer is larger than `rad`.

## Evidence
2D, `drat=2`, x3 in [0, 1] (total mass from the history file at t = 0):

- HEAD: 2.00000 (no density contrast)
- patched: 2.29688 (area of the loop with rad = 0.3 is 0.283)

## Fix
Use the vector potential, which is non-zero exactly inside of the loop for all `iprob`. Limitation: with `amp = 0`, there's no density contrast either.
