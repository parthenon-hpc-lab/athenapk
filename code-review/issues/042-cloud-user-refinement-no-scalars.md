# 042: `cloud` refinement criterion reads out of bounds without passive scalars
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cloud.cpp:267
- Affects: `cloud` with `refinement/type = user` and `hydro/nscalars = 0` (the default)
- Changes results: no
- Patch: [042-cloud-user-refinement-no-scalars.patch](042-cloud-user-refinement-no-scalars.patch)

## Problem
`ProblemCheckRefinementBlock` uses `w(nhydro, k, j, i)`, i.e., the first passive scalar, without checking that there is one.

## Impact
Refinement is decided based on unrelated memory (or the run crashes). There's no error message.

## Evidence
`-i inputs/cloud.in refinement/type=user hydro/nscalars=0`:

- HEAD: runs without any message. With bounds checks: `out of bounds access label=("prim") with indices [0,0,0,5,4,4,4] but extents [1,1,1,5,16,16,16]`
- patched: `refinement/type=user for the cloud problem generator requires hydro/nscalars > 0.`

## Fix
Fail explicitly if there are no scalars.
