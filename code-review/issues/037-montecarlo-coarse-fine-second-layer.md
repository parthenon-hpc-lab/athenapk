# 037: Monte Carlo tracers entering a finer block are spread over two fine cell layers although the gas only enters the first, halving the tracer density along the interface

- Severity: Medium
- Status: Confirmed (run)
- Location: src/particles/tracers/tracers.cpp:1150-1153 (`AdvectTracers`), :1252-1290 (`CenterTracers`)
- Affects: `advection_method = montecarlo` with static mesh refinement, wherever gas flows from coarse to fine
- Changes results: yes, for these runs (tracer positions after a coarse-to-fine crossing)
- Patch: [037-montecarlo-coarse-fine-second-layer.patch](037-montecarlo-coarse-fine-second-layer.patch)

## Problem
A hop into a finer block ends at the center of the coarse ghost cell, i.e. at a corner shared by 2^ndim fine
cells. `CenterTracers` then picks one of all of them:

    const int n_children = (ndim == 3) ? 8 : 4;

Half of these cells are in the second layer behind the coarse face. The mass flux through the coarse face,
which decided about the hop, only enters the first layer. The second layer receives its mass through the
fine faces in between, for which the tracers of the first layer hop separately. So half of the tracers skip
one cell.
The choice is deliberate according to the comment ("Following Cadiou et al. 2019, we randomly select one of
the 8 cells"; I had no access to the paper to check what it prescribes). It is still inconsistent with the
fluxes that define the method.

## Impact
In steady state, with inflow F and hop rate c per tracer, the first layer holds N1 = (F/2)/c, half of what the
gas mass implies, and the second N2 = (F/2 + c N1)/c = F/c, the correct number. The tracer-to-gas ratio, which
Monte Carlo tracers are meant to preserve, is thus wrong by a factor of 2 along every inflow interface.

## Evidence
2D uniform flow (vx = 1, rho = 1) on 64^2 cells with a refined center, 20 tracers per fine cell, rk2, final
time 0.87. Tracers per fine cell column relative to the expectation (Poisson error 3%), starting at the
upstream coarse-fine interface (037-montecarlo-coarse-fine-second-layer.repro.sh/.py):

    HEAD   vx=+1   0.479 0.975 1.024 1.044 1.009 1.025
           vx=-1   0.483 0.949 1.007 0.994 ...   (from the other side)
    patch  vx=+1   0.932 0.985 1.051 1.012 1.018 1.021
           vx=-1   0.970 0.951 1.033 0.960 ...
    3D (Poisson error 1.6%)
    HEAD           0.505 0.998 1.004 0.991 0.986
    patch          1.000 1.015 0.968 1.014 0.989

With the patch: all tracers are at cell centers, 1 and 3 MPI ranks agree bit by bit, the fine cells across
the hop are populated evenly (2028 vs 2069), and cluster_tracers,
cluster_tracers_rkl2, tracer_mass_fluxes and particle_advection pass with their current reference data.

## Fix
On multilevel meshes, a tracer leaving its block is placed a quarter cell behind the face instead of at the
center of the ghost cell. In a finer block this is the center of the first layer along the hop, and still a
corner across it, so `CenterTracers` can tell the directions apart and draws only among the 2^(ndim-1)
cells at the face. In blocks at the same or a coarser level it moves the tracer to the center of the host
cell. Uniform meshes are not touched. The draw among the face cells is uniform, i.e. it does not resolve
differences between the fine fluxes on one coarse face. A regression test like the one above is recommended.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: relative tracer density in the first fine column 0.48 (HEAD) and 0.98 to 1.02 (patched). The argument in "Impact" was re-derived. Severity is Medium since the error is limited to a single layer of cells and the present behavior is a deliberate choice, which the maintainers should confirm (also against Cadiou et al. 2019, which was not accessible for this review).
