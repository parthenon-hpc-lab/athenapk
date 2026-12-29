# 001: First-order flux correction breaks conservation at MeshBlock boundaries
- Severity: Critical
- Status: Confirmed (run)
- Location: src/hydro/hydro.cpp:1284 (`FirstOrderFluxCorrect`), src/hydro/hydro_driver.cpp:553
- Affects: every multi-block run with `hydro/first_order_flux_correct = true` in which a corrected cell touches a block boundary (enabled in cloud.in, orszag_tang.in, shattering.in, turb_with_tracers.in, cluster/my_cluster.input, cluster/hydro_agn_feedback_tracers.in)
- Changes results: yes, whenever a cell next to a block boundary is corrected (identical otherwise)
- Patch: [001-fofc-block-boundary-conservation.patch](001-fofc-block-boundary-conservation.patch)

## Problem
`FirstOrderFluxCorrect` loops over the interior cells of each block and replaces the fluxes on all faces of a "bad" cell by LLF fluxes. If that cell is adjacent to a block boundary, the shared face is stored twice, once in each block. Only the copy owned by the block of the bad cell is replaced. The neighboring block keeps its high-order flux for the same face.

Nothing downstream repairs this: Parthenon's flux correction only communicates from a finer block to its neighbors that are one level coarser (external/parthenon/src/utils/loop_utils.hpp:172), not between blocks on the same level.

## Impact
What leaves one block is not what enters the next, so mass, momentum, energy (and scalars and B) are not conserved, and the solution depends on the block size and thus on the decomposition. FOFC triggers in exactly the extreme cells where these errors matter most.

## Evidence
2D blast wave, 64x64 cells, uniform mesh, periodic, PPM+HLLC+VL2, 60 cycles, one 64x64 block vs. 64 blocks of 8x8:

```
athenaPK -i inputs/blast_3d_amr.in parthenon/mesh/refinement=none parthenon/mesh/nx{1,2}=64 parthenon/mesh/nx3=1 \
  parthenon/meshblock/nx3=1 parthenon/meshblock/nx{1,2}={64|8} parthenon/mesh/nghost=4 hydro/reconstruction=ppm \
  hydro/riemann=hllc hydro/first_order_flux_correct=true hydro/pfloor=1e-12 hydro/dfloor=1e-12 parthenon/time/cfl=0.45 \
  problem/blast/pressure_ratio=1e8 problem/blast/density_ratio=0.01 problem/blast/x1_0=X problem/blast/x2_0=0.03 \
  parthenon/time/nlim=60
```

| x1_0 | blocks | dM/M HEAD | dE/E HEAD | dM/M patched | dE/E patched |
|---|---|---|---|---|---|
| 0.02 | 64x64 | -2.2e-16 | 1.4e-14 | -2.2e-16 | 1.4e-14 |
| 0.02 | 8x8 | **1.2e-04** | **-2.4e-02** | 0 | 1.4e-14 |
| 0.05 | 8x8 | **2.3e-05** | **-1.3e-03** | 6.7e-16 | -3.3e-14 |
| 0.09 | 8x8 | **3.1e-05** | **2.8e-04** | 4.4e-16 | -1.2e-14 |

Difference of the final state between both block sizes: up to 45 % in density at HEAD, bitwise identical with the patch.

3D, 32^3 base grid + one refined level (120 blocks of 8^3), 20 cycles: dE/E = -1.2e-02 at HEAD; -1.2e-13 (1 rank) and 2.2e-16 (4 ranks) with the patch.

## Fix
Cells with corrected fluxes are marked in a new one-component field `fofc_flag`, whose ghost cells are exchanged after the correction. `ApplyNeighborFluxCorrect` then replaces the flux on a block's boundary faces if the ghost cell on the other side was corrected. As the primitives in ghost cells are in sync, both blocks calculate the identical LLF flux. For AMR, the usual flux correction afterwards takes care of fine-coarse faces.

To decide by the maintainers:
- **Cost**: one additional (single component) ghost exchange per stage if FOFC is enabled. An alternative without communication is extending the FOFC check to one layer of ghost cells, but this requires fluxes on one more layer of faces, thus wider stencils and potentially one more ghost zone.
- The patch does not iterate: a cell that becomes bad because of a flux corrected on behalf of a *neighboring block* is not checked again. This can result in relying on the floors slightly more often, but does not affect conservation.
- FOFC also overwrites unsplit diffusive fluxes on the corrected faces (at HEAD and with the patch), i.e., diffusion is locally switched off. This is conservative but undocumented.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: blast wave of the table above with x1_0 = 0.02 and 8x8 blocks. dE/E at HEAD: -2.4e-02 (VL2), -1.7e-02 (RK2), -1.0e-02 (RK3). Combined: at most 2.2e-14 for all three, and the density is identical for 64x64 and 8x8 blocks. The combined version uses the same primitives on both sides of a face as fofc-vl2-primitives.
