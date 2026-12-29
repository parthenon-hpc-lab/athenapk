# 015: Resistivity and anisotropic conduction with `fluid = euler` access nonexistent magnetic fields
- Severity: Medium
- Status: Confirmed (run)
- Location: src/hydro/hydro.cpp:572, src/hydro/hydro.cpp:680
- Affects: `fluid = euler` with `resistivity = ohmic` or `conduction = anisotropic`
- Changes results: no
- Patch: [015-mhd-only-diffusion-with-euler.patch](015-mhd-only-diffusion-with-euler.patch)

## Problem
Both processes use the components IB1 to IB3 of `prim`, which do not exist for `fluid = euler`. There is no check of the combination.

## Impact
Segfault without passive scalars. With three or more scalars, the indices IB1 to IB3 are the scalars, so the code runs and silently "diffuses" those.

## Evidence
- `athenaPK -i inputs/sod.in diffusion/integrator=unsplit diffusion/resistivity=ohmic diffusion/resistivity_coeff=fixed diffusion/ohm_diff_coeff_code=0.01`: segfault at HEAD (same for anisotropic conduction)
- same with `hydro/nscalars=3`: runs without any warning at HEAD
- patched: "Resistivity requires hydro/fluid = glmmhd."

## Fix
Fail explicitly during initialization.
