# 057: Unknown `refinement/type` is silently accepted and disables refinement
- Severity: Low
- Status: Confirmed (run)
- Location: src/hydro/hydro.cpp:817
- Affects: input files with a typo in `refinement/type`, or `type = user` for a problem without refinement criterion
- Changes results: no
- Patch: [057-unknown-refinement-type-ignored.patch](057-unknown-refinement-type-ignored.patch)

## Problem
The chain of `if (refine_str == ...)` has no final `else`, and for `user` the callback is not checked.

## Impact
The simulation runs without (hydro) refinement criterion and without a warning.

## Evidence
`-i inputs/sod.in parthenon/mesh/refinement=adaptive refinement/type=presure_gradient` completes at HEAD; patched: "Unknown refinement type."

## Fix
Fail explicitly (`unset` remains valid).
