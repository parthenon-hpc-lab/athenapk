# 047: `lw_implode` initial conditions depend on the meshblock size and lose their symmetry
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/lw_implode.cpp:52
- Affects: `lw_implode` with more than one meshblock (the example input and test use a single block)
- Changes results: yes for multi-block runs; no for single block runs
- Patch: [047-lw-implode-y0-per-block.patch](047-lw-implode-y0-per-block.patch)

## Problem
The diagonal interface position `y0` is shifted by half a cell to avoid comparisons between (almost) equal numbers, but the shift is determined per block:

```
Real y0 = 0.5 * (x2max + x2min);
for (int j = jb.s; j <= jb.e; j++) {
  if (coords.Xc<2>(j) > y0) {
    // TODO(felker): check this condition for multi-meshblock setups
```

Blocks in the lower half don't contain a cell above the midplane and use the unshifted `y0`. For them, `Xc<2>(j) > y0 - Xc<1>(i)` compares numbers that are equal up to roundoff along the diagonal.

## Impact
Individual cells along the interface are randomly set to the inner or outer state. The solution depends on the decomposition and isn't symmetric about the diagonal, which is the purpose of this test problem.

## Evidence
64x64 cells, tlim = 0.3, compared to a single 64^2 block:

| block size | different cells in ICs | asymmetric cells in ICs | max density difference at t=0.3 |
|---|---|---|---|
| 32^2, HEAD | 7 | 6 | 0.26 |
| 16^2, HEAD | 1 | 2 | 0.16 |
| 32^2 and 16^2, patched | 0 | 0 | 4.2e-15 |

Single block results are identical before and after. Repro: `047-lw-implode-y0-per-block.repro.sh`.

## Fix
Compute `y0` from the global mesh: mid point plus half a cell for even nx2 (identical to the single block result), plus a full cell for odd nx2 (as before). The existing `lw_implode_symmetry` test could use several blocks to cover this.
