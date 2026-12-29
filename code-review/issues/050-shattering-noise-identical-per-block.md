# 050: `shattering` uses the same random perturbations in every meshblock
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/shattering.cpp:212
- Affects: all `shattering` runs with more than one meshblock
- Changes results: yes (different random realization)
- Patch: [050-shattering-noise-identical-per-block.patch](050-shattering-noise-identical-per-block.patch)

## Problem
The perturbations are meant to be random (normal distribution, sigma = 0.01), but the generator is created with the same fixed seed for each block:

```
std::mt19937 rng;
rng.seed(21029);
```

## Impact
The noise is a periodic tiling of the pattern of a single block. All perturbations with wavelengths larger than a block are missing and the initial conditions have an artificial periodicity that depends on the meshblock size. With the example input (128^3 with 64^3 blocks) there are 8 identical copies.

## Evidence
32^3 cells with 16^3 blocks, after removing the cloud density contrast:

- HEAD: noise of all 8 blocks is identical to block 0; the fraction of the noise power in modes with even wavenumbers (the harmonics of the block size) is 1.0.
- patched: all blocks differ; fraction 0.124 (single 32^3 block: 0.123, expected 1/8).

## Fix
Add the global block id to the seed. The result is still independent of the number of ranks. It still depends on the block size. If this is not desired, the noise would need to be derived from the global cell index.
