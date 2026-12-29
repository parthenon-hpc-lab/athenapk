# 065: Bondi-like accretion rate is NaN if no mass has been found in the accretion region
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cluster/agn_triggering.cpp:333-359
- Affects: triggering_mode BOOSTED_BONDI or BOOTH_SCHAYE
- Changes results: no (apart from the first history line)
- Patch: [065-agn-bondi-nan-zero-mass.patch](065-agn-bondi-nan-zero-mass.patch)

## Problem
GetAccretionRate() divides by `agn_triggering_total_mass`, which is 0 before the first reduction and if no cell center is within accretion_radius. EstimateTimeStep() handles this case, GetAccretionRate() does not.

## Impact
agn_feedback_power is NaN in the first history line of every Bondi run. If accretion_radius does not contain a cell center, the feedback power is NaN in every cycle; `power == 0` is then false and a magnetic tower would add NaN fields (code trace, not run).

## Evidence
agn_triggering.in with triggering_mode=BOOSTED_BONDI and thermal feedback enabled: first history entry of agn_feedback_power is `-nan` before and 0.0 after the fix.

## Fix
Return a rate of 0 if the total mass is 0.
