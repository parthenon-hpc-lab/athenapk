# 075: Turbulence forcing becomes NaN if kpeak is not set or does not match the modes
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/turbulence.cpp:625 (kpeak default at :164)
- Affects: Turbulence input without kpeak, or with only modes |k| >= sqrt(2) kpeak
- Changes results: no
- Patch: [075-turb-no-forcing-power-nan.patch](075-turb-no-forcing-power-nan.patch)

## Problem
kpeak defaults to 0.0. The spectrum (k/kpeak)^2 (2 - (k/kpeak)^2) is then clipped to 0 for all modes and `norm = accel_rms / sqrt(0)` turns the acceleration into NaN.

## Impact
Aborts with a misleading 'Got negative pressure' error in the first cycle.

## Evidence
turbulence.in with kpeak=0: negative pressure error before, 'No power in forcing field. Check that kpeak is set...' after the fix.

## Fix
Check the power before normalizing. This covers both the default and mismatched modes.
