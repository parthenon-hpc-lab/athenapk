# 066: AGN feedback velocity and temperature ceilings are applied based on outdated primitives
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cluster/agn_feedback.cpp:380-402
- Affects: Kinetic feedback with a finite agn_feedback/vceil or Tceil (both default to infinity)
- Changes results: yes (only with finite vceil/Tceil)
- Patch: [066-agn-feedback-ceilings-use-stale-prim.patch](066-agn-feedback-ceilings-use-stale-prim.patch)

## Problem
prim is only synchronized with cons inside the jet launching region (`eos.ConsToPrim` at line 377). For every other cell the ceilings use prim of the previous stage, although cons already includes the flux divergence and the thermal feedback of this kernel. Momentum and energy of cons are thus corrected by amounts calculated for a different state.

## Impact
Gas heated or accelerated above the ceiling outside the jet region is not limited; cells that are limited get an inconsistent energy correction.

## Evidence
hydro_agn_feedback.in (32^3 root grid) with thermal+kinetic feedback, fixed_power=1, thermal_radius=0.02, Tceil=1e8, final output: maximum T = 3.04e8 K before and 1.00e8 K after the fix. With all patches of this area applied together, the suites cluster_magnetic_tower, cluster_agn_triggering, cluster_hydro_agn_feedback and cluster_tracers pass (serial).

## Fix
Call ConsToPrim before the ceilings for all cells (the call at the end of the jet branch becomes redundant). Not changed, for the maintainer to decide: the ceilings are skipped altogether if there is no kinetic feedback (`if (jet_density > 0)`), and they are not documented.
