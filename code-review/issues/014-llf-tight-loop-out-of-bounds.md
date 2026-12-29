# 014: `riemann = llf` accesses memory out of bounds and aborts in 1D and 2D
- Severity: Medium
- Status: Confirmed (run)
- Location: src/hydro/hydro.cpp:1043 (`CalculateFluxesTight`)
- Affects: 1D and 2D runs with `hydro/riemann = llf` (both fluids)
- Changes results: no (3D is unchanged; 1D/2D did not work)
- Patch: [014-llf-tight-loop-out-of-bounds.patch](014-llf-tight-loop-out-of-bounds.patch)

## Problem
```c++
      cons_in.GetDim(5) - 1, kb.s, kb.e + 1, jb.s, jb.e + 1, ib.s, ib.e + 1,
```
The loop always includes one extra layer in x2 and x3 to cover the upper faces. In 1D (2D) there are no ghost cells in x2 and x3 (x3), so `j = jb.e + 1` (`k = kb.e + 1`) is outside of the allocated arrays, but the x1 (and x2) flux is still calculated and *written* there.

## Impact
Out-of-bounds writes. In practice, the runs abort with "Got negative pressure" as the memory that is overwritten belongs to other components of the same block.

## Evidence
| run | HEAD | patched |
|---|---|---|
| `-i inputs/sod.in hydro/riemann=llf hydro/reconstruction=dc` (1D) | abort in cycle 1 (negative pressure) | completes; final KE 0.1182 (HLLE: 0.1200) |
| 2D blast, `hydro/riemann=llf hydro/reconstruction=dc` | abort in cycle 1 (negative pressure) | completes; matches HLLE to the expected level |

The regression suites only use LLF in 3D (`convergence`, `mhd_convergence`), which is why this went unnoticed.

## Fix
Only extend the loop into active dimensions.
