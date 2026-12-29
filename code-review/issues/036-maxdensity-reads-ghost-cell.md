# 036: The `maxdensity` refinement criterion includes one ghost cell on the outer x1 side, so refinement is not symmetric in x1

- Severity: Medium
- Status: Confirmed (run)
- Location: src/refinement/other.cpp:32
- Affects: AMR runs with `refinement/type = maxdensity` (e.g. inputs/cloud.in, inputs/advection_3d.in)
- Changes results: yes (blocks left of a dense region are no longer refined because of their neighbor)
- Patch: [036-maxdensity-reads-ghost-cell.patch](036-maxdensity-reads-ghost-cell.patch)

## Problem
    pmb->par_reduce("overdens check refinement", kb.s, kb.e, jb.s, jb.e, ib.s, ib.e + 1, ...

All bounds are interior bounds except the upper x1 bound, which is one too large. The block therefore
also considers the density of the first cell of its outer x1 neighbor, but of no other neighbor.

## Impact
A block just left of a dense region is refined (or kept from derefining), while the mirrored block on
the right is not. This breaks the x1 symmetry of a symmetric problem on the mesh level and refines
blocks without need.

## Evidence
sod.in with 8 blocks in x1, `maxdensity_refine_above=0.5 maxdensity_deref_below=0.3 numlevel=2`, once with
the dense gas (rho = 1) on the left and once mirrored (script: ../repro/refinement.repro.sh).

    HEAD   dense left : 12 blocks, levels L->R [1 1 1 1 1 1 1 1 0 0 0 0]
           dense right: 13 blocks, levels L->R [0 0 0 1 1 1 1 1 1 1 1 1 1]   <- not the mirror image
    patch  dense left : 12 blocks, levels L->R [1 1 1 1 1 1 1 1 0 0 0 0]
           dense right: 12 blocks, levels L->R [0 0 0 0 1 1 1 1 1 1 1 1]

## Fix
Use `ib.e`. If looking ahead to neighbors is wanted, it should cover all directions and sides, as in
`PressureGradient`. No comment or commit message indicates that the extra cell is intended.
