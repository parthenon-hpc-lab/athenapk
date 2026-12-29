# 085: `cloud` refinement criterion includes one ghost cell in x1 and refines asymmetrically
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cloud.cpp:264
- Affects: `cloud` with `refinement/type = user`
- Changes results: slightly (refinement pattern)
- Patch: [085-cloud-refinement-off-by-one.patch](085-cloud-refinement-off-by-one.patch)

## Problem
The reduction goes from `ib.s` to `ib.e + 1`, but the bounds of `par_reduce` are inclusive. The other directions use the interior only.

## Impact
Blocks are refined if the first cell of the right neighbor contains the cloud, but not if the last cell of the left neighbor does. A symmetric setup is refined asymmetrically.

## Evidence
`inputs/cloud.in` with `refinement/type=user`, 32x40x32 cells, 8^3 blocks, 2 levels and r_cloud = 375 pc (so that the scalar ends in the last cell before the block boundaries at x1 = +-375 pc). Number of fine blocks at x1 < 0 and x1 > 0 in the initial mesh:

- HEAD: 64 and 32
- patched: 32 and 32

## Fix
Use `ib.e`. The same pattern in src/refinement/other.cpp:32 (maxdensity) is covered by the review of that file.
