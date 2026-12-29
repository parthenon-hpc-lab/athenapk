# 022: The default `rho_fix` is converted with kpc^3 instead of cm^3 and is wrong by a factor of about 3e64
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cluster/hydrostatic_equilibrium_sphere.cpp:54-55
- Affects: cluster runs that do not set `hydrostatic_equilibrium/rho_fix`
- Changes results: only for runs relying on the default (all inputs in the repository set it)
- Patch: [022-hse_default_rho_fix_units.patch](022-hse_default_rho_fix_units.patch)

## Problem
`8.607065015897638e-30 * units.g() / pow(units.kpc(), 3)`: the number is a typical density at the virial radius in g/cm^3, and the default `r_fix` next to it is 1954 kpc, but the conversion treats it as g/kpc^3.

## Impact
The default gives an essentially zero density at `r_fix`. The integration still "succeeds" and yields an unphysical atmosphere (0.1 K at 1953 kpc) without a warning.

## Evidence
Before/after driver: `../repro/verify_all.repro.sh` (section "rho_fix"); binaries are pristine HEAD and HEAD + this patch only. Input: `022-hse_default_rho_fix_units.repro.in` (everything at its defaults, kpc units). From test_he_sphere.dat at r=1953.49 kpc:
```
HEAD:    rho = 7.05e-22 code (default rho_fix 4.3e-73)   T = 0.10 K
patched: rho = 1.272e-08 code (= 8.6e-30 g/cm^3)         T = 6.9e7 K
```

## Fix
Use `units.g_cm3()`.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: before/after behavior reproduced.
