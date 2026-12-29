# 017: Stellar feedback removes gas but not its passive scalars, so tracer concentrations grow far above one
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cluster/stellar_feedback.cpp:159
- Affects: stellar feedback in combination with `hydro/nscalars > 0`, in particular `agn_feedback/enable_tracer = true`
- Changes results: yes (only the passive scalars; the gas is unchanged)
- Patch: [017-stellar-feedback-keeps-passive-scalars.patch](017-stellar-feedback-keeps-passive-scalars.patch)

## Problem
The gas converted to stars is removed with `AddDensityToConsAtFixedVelTemp()`, which updates density, momentum and energy, but not the scalar densities. The following `ConsToPrim` divides the unchanged scalar density by the reduced gas density. Same cause as [026](026-agn-accretion-keeps-passive-scalars.md).

## Impact
The scalar mass of the gas that formed stars remains on the grid and is concentrated in the remaining gas. As feedback acts repeatedly on the same dense cells, the error accumulates. Thresholds based on the tracer (e.g., `reductions/agn_tracer_thresh`) are affected, too.

## Evidence
hydro_agn_feedback.in (32^3, uniform mesh, 3 cycles) with `nscalars=1`, `enable_tracer=true` and stellar feedback in the entire domain with a density threshold below the ambient density. Maximum tracer concentration (cannot exceed 1):

- HEAD: 14.81
- patched: 1.000000 (density identical in both)

## Fix
Remove the scalars at fixed concentration. Alternatively, extend the helper `AddDensityToConsAtFixedVelTemp` to include scalars, which covers this and both AGN accretion kernels (cf. [026](026-agn-accretion-keeps-passive-scalars.md)).
