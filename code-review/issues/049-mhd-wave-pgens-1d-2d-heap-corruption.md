# 049: `cpaw` and `linear_wave_mhd` write out of bounds (and crash) in 1D and 2D
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cpaw.cpp:255, src/pgen/cpaw.cpp:289, src/pgen/linear_wave_mhd.cpp:397, src/pgen/linear_wave_mhd.cpp:425
- Affects: every 1D or 2D run with `problem_id = cpaw` or `linear_wave_mhd`
- Changes results: no for 3D runs (identical errors); 1D/2D start to work
- Patch: [049-mhd-wave-pgens-1d-2d-heap-corruption.patch](049-mhd-wave-pgens-1d-2d-heap-corruption.patch)

## Problem
Both files are documented as "for 1D/2D/3D problems", but the vector potential is stored in arrays with `ncellsk(entire)` x `ncellsj(entire)` x `ncellsi(entire)` cells and filled with

```
for (int k = kb.s - 1; k <= kb.e + 1; k++) {
  for (int j = jb.s - 1; j <= jb.e + 1; j++) {
```

In 2D `kb.s = kb.e = 0` and there is a single k layer, so k = -1 and k = 1 are written, and the curl reads them again. The same holds for j in 1D.

## Impact
Heap corruption in the problem generator. All 1D/2D runs tried abort during initialization with a glibc message that doesn't point to the cause. Existing tests and inputs only use 3D.

## Evidence
`-i inputs/cpaw.in problem/cpaw/ang_2=0. parthenon/mesh/nx3=1 parthenon/meshblock/nx3=1` (32x16 cells, 16x16 blocks):

- HEAD: `munmap_chunk(): invalid pointer`, abort. 1D aborts as well.
- HEAD with bounds checks: `out of bounds access label=("a1") with indices [18446744073709551615,1,1] but extents [1,12,12]`

`-i inputs/linear_wave3d.in job/problem_id=linear_wave_mhd hydro/fluid=glmmhd problem/linear_wave/ang_2=0. parthenon/mesh/nx3=1 parthenon/meshblock/nx3=1`:

- HEAD: `free(): invalid next size (normal)`, abort. Same `a1` message with bounds checks.

With the patch (RMS L1 error, fast wave, one period):

| | N=16 | N=32 | N=64 |
|---|---|---|---|
| linear_wave_mhd 2D (2N x N) | 1.658e-07 | 5.365e-08 | 1.284e-08 |
| linear_wave_mhd 1D (N) | 1.946e-07 | 6.823e-08 | 1.682e-08 |

The 2D value for N=16 is identical to a 3D HEAD run of the same wave with 8 cells in x3 (1.658440e-07). 3D `cpaw` is unchanged (1.706992e-02 before and after).

## Fix
The vector potential is evaluated directly at the cell centers needed for the curl (small lambdas) instead of being stored. This removes the scratch arrays and works in the ignorable directions, where the derivative is still needed (e.g., Bx = dAz/dy in 1D). No change for 3D.

A 1D/2D variant of the `mhd_convergence` test would be worthwhile. See also [046](046-linear-wave-2d-default-angle.md): without setting the angles, 2D runs don't crash anymore but the wave is not an in-plane wave.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: at HEAD, linear_wave_mhd in 2D aborts and cpaw in 2D hangs until it is killed. Both run with the patches.
