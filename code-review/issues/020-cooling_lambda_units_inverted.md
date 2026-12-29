# 020: `cooling/lambda_units_cgs` is applied inversely: a factor of 10 makes cooling 10 times slower
- Severity: Medium
- Status: Confirmed (run)
- Location: src/hydro/srcterms/tabular_cooling.cpp:50-51, 134
- Affects: runs with tables that are not in erg cm^3/s, i.e., `lambda_units_cgs != 1`
- Changes results: no for `lambda_units_cgs = 1` (all inputs and tests in the repository); yes otherwise
- Patch: [020-cooling_lambda_units_inverted.patch](020-cooling_lambda_units_inverted.patch)

## Problem
docs/input.md calls the parameter "Conversion factor of the cooling rate relative to CGS units" and inputs/cluster/cooling.in "erg cm^3/s in cgs, as used in schure.cooling", i.e., Lambda_cgs = 10^table * lambda_units_cgs. The code computes `lambda_units = lambda_units_cgs / (erg cm^3/s in code units)` and `log_lambda - log10(lambda_units)`, i.e., Lambda_cgs = 10^table / lambda_units_cgs.

## Impact
The cooling rate is wrong by lambda_units_cgs^2. For example, a table in units of 1e-23 erg cm^3/s with `lambda_units_cgs = 1e-23` gives rates too large by 1e46.

## Evidence
Before/after driver: `../repro/verify_all.repro.sh` (section "lambda"); binaries are pristine HEAD and HEAD + this patch only.
Initial cooling-limited dt (cooling/cfl=1e-3, proportional to 1/Lambda):
```
lambda_units_cgs   HEAD         patched
1                  1.03606e-07  1.03606e-07
10                 1.03606e-06  1.03606e-08
```

## Fix
Multiply instead of divide. **Maintainer decision:** the documentation supports this reading, but anyone who worked around the behaviour by passing the inverse factor would see a change. It needs a CHANGELOG entry (or, alternatively, keep the code and document the parameter as a divisor).

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: before/after behavior reproduced.
