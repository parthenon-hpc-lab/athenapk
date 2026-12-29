# 034: Tracer injection hashes `time * 1e9` as an integer, so with large or small code time units the same cells are selected in every step

- Severity: Medium
- Status: Confirmed (run)
- Location: src/particles/custom_rng.hpp:60-75 (`SeedFromIndices`), used in src/particles/particles_utils.cpp:185 and :254
- Affects: dynamic tracer injection (`SWARM_NAME_injection_enabled`) if the simulation time exceeds ~1.8e10 code units or the timestep is below ~1e-9 code units, e.g. runs in CGS units (the default scales of the `units` block are 1)
- Changes results: yes, all runs with dynamic injection draw different (equally valid) random numbers; reference data of cluster_tracers, cluster_tracers_rkl2 and cluster_ito_tracers must be regenerated
- Patch: [034-injection-seed-time-units.patch](034-injection-seed-time-units.patch)

## Problem
    // Since time is of order 1, need multiplication by 1e9 to keep the precision
    uint64_t time_scaled = static_cast<uint64_t>(time * 1e9);

The time is what makes the draws of successive steps differ. But
- for time > 1.8e10 the product exceeds the uint64 range. The conversion is undefined behavior and gives
  a constant in practice,
- for dt < 1e-9 consecutive steps truncate to the same integer.

## Impact
Each cell gets the same random number in every step. Cells with a number below the injection probability
inject in *every* step, all others never. The total rate looks right, but all tracers come from a few
cells, and those of the same cell are injected at the same position.

## Evidence
Uniform gas at rest, 32^2 cells, all eligible, 100 steps, montecarlo, box size and injection timescale
scaled together (034-injection-seed-time-units.repro.sh/.py):

    HEAD   box 1      t=0.73     1457 injected, 777 of 1024 cells hit (Poisson: 777), max 6 per cell
           box 1e13   t=7.3e12   1300 injected,  13 of 1024 cells hit (Poisson: 736), max 100 per cell
           box 1e-10  t=7.3e-11  1300 injected,  13 of 1024 cells hit (Poisson: 736), max 100 per cell
    patch  all three             1455 injected, 782 of 1024 cells hit (Poisson: 777), max 6 per cell

## Fix
Hash the cycle number instead, as the Monte Carlo and Ito draws already do (`TracerRoll`). It is saved in
restart files, so restarts keep reproducing the uninterrupted run, and the result no longer depends on
the units. If existing reference data must be kept, the bit pattern of `time` could be hashed only
outside the safe range, which is harder to justify.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: 13 (HEAD) and 782 (patched) distinct cells hit for the box size of 1e13.
