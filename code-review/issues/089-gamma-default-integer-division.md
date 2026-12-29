# 089: Default for `hydro/gamma` in `blast` and `rand_blast` evaluates to 1
- Severity: Low
- Status: Confirmed (code trace)
- Location: src/pgen/blast.cpp:132, src/pgen/rand_blast.cpp:125
- Affects: latent, currently no one
- Changes results: no
- Patch: [089-gamma-default-integer-division.patch](089-gamma-default-integer-division.patch)

## Problem
`pin->GetOrAddReal("hydro", "gamma", 5 / 3)` uses an integer division, so the default is 1 and gm1 = 0.

## Impact
Not reachable at the moment, as the hydro package already requires `hydro/gamma` for the only supported EOS (`pin->GetReal("hydro", "gamma")`, src/hydro/hydro.cpp:516). If that changed, the energy would be infinite.

## Evidence
`5 / 3 == 1` in C++.

## Fix
Use `GetReal` as in the other problem generators.
