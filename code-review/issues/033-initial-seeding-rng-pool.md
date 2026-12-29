# 033: Random initial tracer positions depend on the hardware, and consecutive `initial_rng_seed` values only shift the pattern by one block

- Severity: Medium
- Status: Confirmed (run)
- Location: src/particles/tracers/tracers.cpp:724-727 (`SeedInitialTracers`)
- Affects: runs with `initial_seed_method = random_per_block`, if results are compared between different hardware or between different values of `initial_rng_seed`
- Changes results: yes, all initial random positions change; reference data of the turbulence test must be regenerated
- Patch: [033-initial-seeding-rng-pool.patch](033-initial-seeding-rng-pool.patch)

## Problem
    uint64_t seed = static_cast<uint64_t>(pmb->gid) + static_cast<uint64_t>(rng_seed) + ...

`gid + rng_seed` is the same for (block 1, seed 0) and (block 0, seed 1).

## Impact
Realizations with seeds 0, 1, 2, ... are not independent: all blocks but one contain the exact tracer pattern of
the next block in the previous realization. A single run is fine.

In addition, the random numbers come from a Kokkos pool with one generator state per thread (or per slot on a GPU),
so which state a tracer uses, and thus its position, depends on the hardware and the thread placement. The regression
test `turbulence` compares with reference data for one particular choice and fails for other builds (see below).

## Evidence
2D uniform mesh, 16 blocks, 5120 tracers per block, seeds 0 and 1, positions relative to the block corner
(033-initial-seeding-rng-pool.repro.py on the cycle 0 restart files):

    HEAD   block g (seed 1) vs block g+1 (seed 0): max |dx| = 2.8e-17
    patch  block g (seed 1) vs block g+1 (seed 0): max |dx| = 0.25 (independent)
           1 and 3 MPI ranks identical; chi^2/dof of the counts per cell 1.02 (HEAD 1.00)

Hardware dependence: on pristine HEAD, the `turbulence` test (2 ranks, serial Kokkos backend) fails for all tracer
variables. Exactly 4 of the 512 tracers agree with `ref_data.pkl`, and these are the first tracer of each of the 4 blocks
(the only one whose draw does not depend on the draws before). The others are at unrelated positions (median distance
0.50 in the unit box, 0.48 expected for random pairs). So the seeds are the same, but the sequence is not. That the
reference data was created with a GPU or threaded build is an inference, not verified.
This may also be behind "Needs further investigation at some point" in a7d86f52.

## Fix
Draw the positions with `TracerRoll`, keyed on seed, population and tracer ID, like all later draws. This also
removes the second random number generator. Smaller alternative for the seeds only, which keeps the
positions for the default seed (0) but not hardware independence: multiply `rng_seed` by a large odd constant.
