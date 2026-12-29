# 082: `xyvelocity_gradient` refinement reads out of bounds and crashes on 1D meshes

- Severity: Low
- Status: Confirmed (run)
- Location: src/refinement/gradient.cpp:77-86
- Affects: 1D AMR runs with `refinement/type = xyvelocity_gradient`
- Changes results: no (2D and 3D unchanged)
- Patch: [082-velocity-gradient-1d-out-of-bounds.patch](082-velocity-gradient-1d-out-of-bounds.patch)

## Problem
`VelocityGradient` always loops over `jb.s - 1 .. jb.e + 1` and reads `j +- 1`. In 1D there are no x2
ghost cells, so it reads `j = -2 .. 2` of an array with a single j index, i.e. other variables or unrelated
memory. `PressureGradient` handles the dimensions separately, this function does not.

## Impact
Segmentation fault, or refinement decisions from unrelated memory.

## Evidence
sod.in with uniform gas at rest, `refinement=adaptive refinement/type=xyvelocity_gradient` (script:
../repro/refinement.repro.sh):

    HEAD   exit 139 (segmentation fault) at initialization
    patch  exit 134, "refinement/type = xyvelocity_gradient requires a 2D or 3D mesh."

## Fix
Fail with a clear message. A y-gradient of vx does not exist in 1D and the name asks for the xy plane.
