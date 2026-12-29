# 013: Enabled diffusive processes are silently ignored if no diffusion integrator is set
- Severity: Medium
- Status: Confirmed (run)
- Location: src/hydro/hydro.cpp:711
- Affects: input files with conduction, viscosity or resistivity, but without `diffusion/integrator` (default: `none`)
- Changes results: no (affected runs now fail with a message)
- Patch: [013-diffusion-without-integrator-ignored.patch](013-diffusion-without-integrator-ignored.patch)

## Problem
`diffusion/integrator` defaults to `none`, in which case neither the unsplit nor the RKL2 fluxes are calculated, independent of which processes are enabled.

## Impact
A run that is supposed to be, e.g., conductive is not. There is no warning.

## Evidence
- `athenaPK -i inputs/diffusion.in diffusion/integrator=none` (with `conduction = anisotropic`) completes at HEAD
- patched: "Diffusive processes are enabled but would be ignored without an integrator. Please set diffusion/integrator to either 'unsplit' or 'rkl2'."

## Fix
Fail explicitly. None of the input files and tests in the repository relies on the current behavior.
