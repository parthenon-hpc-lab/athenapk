# 070: AGN section of the cluster docs lists an invalid triggering mode and several formulas that differ from the code
- Severity: Low
- Status: Confirmed (run)
- Location: docs/cluster.md:210-216,238,255,261-264,280,319,386,470; src/pgen/cluster/agn_triggering.cpp:40; src/pgen/cluster/cluster_utils.hpp:24,40; src/pgen/cluster/magnetic_tower.cpp:60
- Affects: Users of the docs
- Changes results: no
- Patch: [070-docs-cluster-agn-mismatches.patch](070-docs-cluster-agn-mismatches.patch)

## Problem
- `triggering_mode = BONDI_SCHAYE` does not exist, the code expects `BOOTH_SCHAYE` (the reference is Booth & Schaye 2009).
- Docs: accreted mass is removed with unchanged momentum and energy density. Code: at fixed velocity and temperature.
- Docs: thermal feedback mass is added at the existing velocity and temperature. Code: at fixed velocity without thermal energy.
- Injected jet momentum density is density * velocity, not velocity**2.
- Tower mass normalization is 1/(pi^(3/2) l^3), not 3 pi/(2 l^3).

## Impact
Following the docs for the Booth-Schaye mode aborts; the others mislead when analyzing simulations.

## Evidence
triggering_mode=BONDI_SCHAYE: 'Unrecognized AGNTriggeringMode: "BONDI_SCHAYE"'. The remaining items follow from the lines given above; the integral of exp(-r^2/l^2) is pi^(3/2) l^3.

## Fix
Docs only. This assumes the code is the intended behaviour, which the maintainer should confirm for the thermal energy of the mass added by thermal feedback.
