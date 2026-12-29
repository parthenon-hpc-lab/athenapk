# 016: `relDivB` in the history output depends on the x3 extent in 2D and reads out of bounds in 1D
- Severity: Medium
- Status: Confirmed (run)
- Location: src/hydro/hydro.cpp:189
- Affects: history output of 1D and 2D MHD runs
- Changes results: diagnostic only (2D and 1D MHD history files)
- Patch: [016-reldivb-history-1d-2d.patch](016-reldivb-history-1d-2d.patch)

## Problem
The length scale L in L |div B| / |B| always contains the cell widths of all three dimensions, and the x2 derivative is always evaluated.

## Impact
In 2D, dx3 is the full (and arbitrary) extent of the domain in x3 and usually much larger than dx1 and dx2, so relDivB is dominated by it. In 1D, the access at j +- 1 is out of bounds.

## Evidence
2D field loop, identical except for the x3 extent (1 vs. 10):

| | x3 width 1 | x3 width 10 |
|---|---|---|
| HEAD, t = 0 | 2.20324e-17 | 2.20270e-16 |
| patched, t = 0 | 4.86732e-19 | 4.86732e-19 |

1D, uniform B (`diffusion.in`, `iprob=10`, nx2 = 1), i.e., div B = 0 exactly: relDivB = 0.65 at HEAD and 0 with the patch. A build with Kokkos bounds checks reports `out of bounds access label=("cons") with indices [0,1,2] but extents [1,1,36]`.

## Fix
Only include active dimensions. Not changed here: as |div B| is divided by the local |B|, regions with tiny but non-zero fields dominate the average (the field loop reaches values > 1e40 after a few steps). A floor or normalization by the mean field would be more robust, but is a design decision.
