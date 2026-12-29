# 083: `advection` interprets `tlim` in units of the wrong period unless the flow is along the space diagonal
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/advection.cpp:59
- Affects: `advection` with a velocity that is not parallel to the 3D domain diagonal
- Changes results: yes (`tlim`) for such velocities; no for inputs/advection_3d.in
- Patch: [083-advection-period.patch](083-advection-period.patch)

## Problem
"reinterpret tlim as the number of orbital periods" uses `diag / vmag`, where `diag` always contains all three dimensions. This is the period only for a flow along the space diagonal.

## Impact
For `vx = 1, vy = vz = 0` in a unit box, the period is 1, but `tlim = 1` is converted to sqrt(3). The final profile isn't at its initial position, which is what this setup is used for. Same for all 2D setups.

## Evidence
`-i inputs/advection_3d.in` prints:

| | HEAD | patched |
|---|---|---|
| v = (1,1,1) | tlim=1.00 | tlim=1.00 |
| v = (1,0,0) | tlim=1.73 | tlim=1.00 |

## Fix
Use the longest crossing time along the axes. It's identical to the current value for flows along the space diagonal and also correct along the axes and face diagonals. For arbitrary directions, there might not be a (short) period. `tlim` is not modified for v = 0.
