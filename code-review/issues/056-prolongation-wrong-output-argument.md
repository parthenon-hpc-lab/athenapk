# 056: Wrong output argument for the x3 gradient in the min-mod prolongation
- Severity: Low
- Status: Confirmed (code trace)
- Location: src/hydro/prolongation/custom_ops.hpp:117
- Affects: nobody at the moment (latent)
- Changes results: no
- Patch: [056-prolongation-wrong-output-argument.patch](056-prolongation-wrong-output-argument.patch)

## Problem
`GradMinMod(..., dx3m, dx3p, gx3m, dx3p)` passes `dx3p` instead of `gx3p` as the last output argument (compare to x1 and x2).

## Impact
None at the moment: `dx3p` is not used afterwards and `gx3p` is unused. It would be a bug as soon as one of them is used.

## Evidence
Comparison with the calls for x1 and x2 a few lines above.

## Fix
Pass `gx3p`.
