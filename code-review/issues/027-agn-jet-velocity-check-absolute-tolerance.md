# 027: Valid kinetic_jet_velocity settings are rejected at startup due to an absolute round-off tolerance
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cluster/agn_feedback.cpp:136-139
- Affects: Runs setting kinetic_jet_velocity, alone or together with kinetic_jet_temperature
- Changes results: no (only allows runs that aborted before)
- Patch: [027-agn-jet-velocity-check-absolute-tolerance.patch](027-agn-jet-velocity-check-absolute-tolerance.patch)

## Problem
```
fabs(kinetic_jet_velocity_ - sqrt(2 * (eps c^2 - (1 - eps) * kinetic_jet_e_))) < 10 * epsilon
```
compares a velocity in code units (13.7 for the shipped inputs, 1.3e4 in km/s) with 2.2e-15. If only v_jet is given, e_jet is derived from it and converting back does not recover v_jet exactly; the difference is amplified for v_jet well below the maximum. If both are given, as described in the docs, all digits would need to match.

## Impact
Depending on the last bits of the value, a valid setup aborts with 'Specified kinetic jet velocity and temperature are incompatible with mass to energy conversion efficiency'.

## Evidence
hydro_agn_feedback.in without kinetic_jet_temperature, nlim=0, varying kinetic_jet_velocity: 0.5, 1 and 3 are REJECTED; 1.5, 2, 2.5, 3.5, 4, 4.5, 6, 7, 8, 9, 11 are accepted. All 14 are accepted after the fix.
Same arithmetic for 1e5 random velocities (repro.cpp): velocity-only is rejected in 13% (code velocity Mpc/Gyr, eps=1e-3) to 45% (km/s) of the cases; giving both with v_jet to 12 digits is rejected in >99.9%.
With the fix, an inconsistent pair (v=5 and T=1e7) is still rejected.

## Fix
Compare the energies relative to eps c^2 with a tolerance of 1e-8. The value of the tolerance is a judgement call; NaNs still fail.
