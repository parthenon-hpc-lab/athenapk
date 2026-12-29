# 005: `riemann = llf` silently ignores all diffusive processes with the unsplit integrator
- Severity: High
- Status: Confirmed (run)
- Location: src/hydro/hydro.cpp:1016 (`CalculateFluxesTight`)
- Affects: `hydro/riemann = llf` with `diffusion/integrator = unsplit`
- Changes results: yes, for the affected combination
- Patch: [005-llf-ignores-unsplit-diffusion.patch](005-llf-ignores-unsplit-diffusion.patch)

## Problem
Diffusive fluxes are added at the end of the general `CalculateFluxes` (`if (diffint == DiffInt::unsplit) CalcDiffFluxes(...)`). The specialized flux function for LLF, `CalculateFluxesTight`, does not contain this call.

## Impact
Viscosity, conduction and resistivity are configured, restrict the timestep, but have no effect. No warning is issued.

## Evidence
3D viscous diffusion of a Gaussian vy profile (`diffusion.in`, `iprob=30`, `riemann=llf`, dc, unsplit, tlim=0.05). Peak vy (initially ~7.95e-7):

| | viscosity=none | viscosity=isotropic |
|---|---|---|
| HEAD | 7.95019e-07 | 7.95019e-07 (difference of 2e-7 relative, because of the smaller dt) |
| patched | 7.95019e-07 | 7.58288e-07 |

## Fix
Add the same call to `CalculateFluxesTight`.
