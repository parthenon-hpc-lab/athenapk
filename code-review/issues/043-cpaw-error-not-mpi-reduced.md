# 043: `cpaw` error is not reduced over MPI ranks and is written by every rank
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cpaw.cpp:180
- Affects: `cpaw` with `compute_error = true` (set in inputs/cpaw.in) on more than one rank
- Changes results: diagnostic output only (cpaw-errors.dat for more than one rank)
- Patch: [043-cpaw-error-not-mpi-reduced.patch](043-cpaw-error-not-mpi-reduced.patch)

## Problem
`UserWorkAfterLoop` sums the error over the blocks of the local rank only, divides by the **global** number of cells (`mesh->GetTotalCells()`), and then every rank opens and writes `cpaw-errors.dat`. The `MPI_Reduce` and the `my_rank == 0` guard that `linear_wave.cpp` and `linear_wave_mhd.cpp` have are missing.

## Impact
The reported error is too small by about the number of ranks and depends on the decomposition. In addition, the ranks race for the file: rows are duplicated or overwritten.

## Evidence
`mpirun -np N athenaPK -i inputs/cpaw.in` with 32x16x16 cells and 16^3 blocks:

| ranks | RMS error, HEAD | RMS error, patched |
|---|---|---|
| 1 | 1.706992e-02 | 1.706992e-02 |
| 2 | 8.534958e-03 | 1.706992e-02 |

## Fix
Same reduction and rank 0 guard as in the linear wave problem generators.
