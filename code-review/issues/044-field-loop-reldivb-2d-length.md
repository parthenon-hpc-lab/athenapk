# 044: `UserRelDivB` of `field_loop` is dominated by the ignored x3 extent in 2D
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/field_loop.cpp:87
- Affects: 2D `field_loop` runs (such as inputs/field_loop.in)
- Changes results: diagnostic only (2D)
- Patch: [044-field-loop-reldivb-2d-length.patch](044-field-loop-reldivb-2d-length.patch)

## Problem
The length scale L in L |div B| / B0 is calculated from the cell widths of all three dimensions. In 2D, dx3 is the full extent of the domain in x3 (1.0 in the example, compared to dx1 = dx2 = 0.0156). This is the pgen's own copy of the problem described for the package version in `core/reldivb-history-1d-2d`.

## Impact
The reported divergence error is overestimated by dx3/sqrt(dx1^2 + dx2^2) (a factor of 45 for the example input) and scales with an irrelevant parameter.

## Evidence
2D run with 32x16 cells after 6 cycles. Given that the output is a volume integral, a factor of 10 is expected between the two columns:

| | x3 extent 1 | x3 extent 10 | ratio |
|---|---|---|---|
| HEAD | 1.19286e-01 | 1.18828e+01 | 100 |
| patched | 1.05026e-02 | 1.05026e-01 | 10 |

## Fix
Only include active dimensions in L. For the maintainer: in contrast to `relDivB` of the hydro package, the value is not normalized by the domain volume. This isn't documented and not changed here.
