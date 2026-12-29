# 073: MHD turbulence with b0=0 or an unknown b_config initializes NaN magnetic fields
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/turbulence.cpp:445,513
- Affects: fluid=glmmhd with b0=0 or b_config outside of 0,1,2,4
- Changes results: no
- Patch: [073-turb-b0-zero-nan-field.patch](073-turb-b0-zero-nan-field.patch)

## Problem
`b_norm = sqrt(mag_en_sum / V / (0.5 * b0 * b0))` is 0/0 for b0=0, and 0 for an unknown b_config (no field is set); the fields are then divided by it. Only b_config=3 is checked.

## Impact
Aborts with an unrelated 'Got negative pressure' message (or continues with NaNs if a pressure floor is set; code trace).

## Evidence
b0=0: 'Applying norm factor of -nan to B field' followed by the negative pressure error; b_config=5: 'norm factor of 0' and the same error. After the fix b0=0 gives 'Initial magnetic field is normalized to b0, which must not be zero.'

## Fix
Explicit checks. If b0=0 should be supported (zero field), skip the normalization instead.
