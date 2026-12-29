# 078: `pressure_gradient` refinement never refines on 1D meshes, without any message

- Severity: Low
- Status: Confirmed (run)
- Location: src/refinement/gradient.cpp:54-56
- Affects: 1D AMR runs with `refinement/type = pressure_gradient`
- Changes results: yes, for 1D runs with this criterion (refinement starts to work); 2D and 3D unchanged
- Patch: [078-pressure-gradient-1d-noop.patch](078-pressure-gradient-1d-noop.patch)

## Problem
    } else {
      return AmrTag::same;
    }

The user sets `refinement = adaptive`, a type and a (validated) threshold, but in 1D the criterion always
returns `same`.

## Impact
A 1D AMR run silently stays at the root resolution.

## Evidence
sod.in, `refinement=adaptive numlevel=3 threshold_pressure_gradient=0.1`, 8 root blocks (script:
../repro/refinement.repro.sh):

    HEAD   8 blocks,  levels L->R [0 0 0 0 0 0 0 0]
    patch  12 blocks, levels L->R [0 0 0 1 2 2 2 2 1 0 0 0]   (discontinuity at the center)

## Fix
Adds the 1D version of the same expression. Alternatively fail with an error, but 1D is supported by the
rest of the code and the addition is small.
