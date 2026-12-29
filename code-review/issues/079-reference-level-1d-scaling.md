# 079: `SWARM_NAME_reference_level` scales the number of tracers by 4 per level in 1D instead of 2

- Severity: Low
- Status: Confirmed (run)
- Location: src/particles/particles_utils.hpp:74 (`CalculateRefinementScale`)
- Affects: 1D runs with mesh refinement and `SWARM_NAME_reference_level >= 0` (initial seeding and injection)
- Changes results: only for such 1D runs
- Patch: [079-reference-level-1d-scaling.patch](079-reference-level-1d-scaling.patch)

## Problem
    const Real children_per_level = (ndim == 3) ? 8.0 : 4.0;

1D is treated as 2D. docs/input.md gives the factor as 2^ndim.

## Impact
Tracers per volume differ by a factor of 2 per level between refinement levels, which is what the parameter is
supposed to avoid.

## Evidence
1D sod.in, one refined region, 32 cells per block, 10 tracers per cell, `tracers_reference_level=0`
(second part of [080](080-tracer-derivatives-1d-out-of-bounds.md).repro.sh/.py):

    HEAD   320 tracers per level 0 block,  80 per level 1 block
    patch  320 tracers per level 0 block, 160 per level 1 block   (half the volume)

## Fix
Use `1 << ndim`. 2D and 3D are unchanged.
