# 030: Random mode selection can pick k=0 so that large scale cluster perturbations abort at startup
- Severity: Medium
- Status: Confirmed (run)
- Location: src/utils/few_modes_ft.cpp:439
- Affects: Cluster init_perturb with k_peak < 2, i.e. l_peak larger than half the box
- Changes results: no (only allows runs that aborted before)
- Patch: [030-fmft-random-modes-zero-mode.patch](030-fmft-random-modes-zero-mode.patch)

## Problem
`k_low = floor(k_peak/2)` is 0 for k_peak < 2. For k = (0,0,0) the amplitude is 0 (not < 0), so none of the rejection conditions applies and the mode is accepted. The FewModesFT constructor then requires that the 0 mode is not included.

## Impact
'Forcing normalization is handled separately so do not include the 0 mode.' for an input in which the user has no control over the modes.

## Evidence
agn_triggering.in with uniform gas at rest, sigma_v=0.1, k_peak_v=1.9 (40 modes), rseed_v=1..8: all 8 seeds abort before, all 8 run after the fix.

## Fix
Reject k_mag == 0. The sequence of random numbers and thus the modes of all working setups are unchanged. For k_peak close to 1 there are fewer than 40 valid modes, so that num_modes still needs to be reduced (existing explicit error).
