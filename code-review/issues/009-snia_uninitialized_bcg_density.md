# 009: SNIA feedback uses an uninitialised BCG density normalisation, so injected mass and energy are arbitrary
- Severity: High
- Status: Confirmed (run)
- Location: src/pgen/cluster/cluster_gravity.hpp:145-155 (constructor; members declared at 38, 46; used at 211, 219), src/pgen/cluster/snia_feedback.cpp:110
- Affects: every run with SNIA feedback enabled (non-zero `power_per_bcg_mass` or `mass_rate_per_bcg_mass`)
- Changes results: yes, for all runs with SNIA feedback; no existing test covers it
- Patch: [009-snia_uninitialized_bcg_density.patch](009-snia_uninitialized_bcg_density.patch)

## Problem
`ClusterGravity::rho_from_r` uses `rho_const_bcg_` (and `rho_const_nfw_`), but the constructor only sets `g_const_nfw_` and `g_const_bcg_`. The helpers `calc_rho_const_nfw`/`calc_rho_const_bcg` exist and are never called (`git log -S"rho_const_bcg_ ="` finds no assignment in the whole history). `SNIAFeedback` is the only user of `rho_from_r`.

## Impact
The injection rate is proportional to whatever was on the stack when the object was built. In the test build this happened to be 1.0e-6, numerically equal to `m_smbh`, rather than M_bcg*r_bcg/(2 pi). The rate therefore does not depend on `m_bcg_s` at all, and may change with compiler, flags or call sequence.

## Evidence
Before/after driver: `../repro/verify_all.repro.sh` (section "SNIA"); binaries are pristine HEAD and HEAD + this patch only.
hse.in, 32^3, one cycle of dt=1e-3, mass_rate_per_bcg_mass=1e4; expectation is rate*dt*sum(rho_Hernquist dV) on the grid:
```
                 HEAD dM      patched dM   expected
m_bcg_s=1e-3     1.19655e-2   7.6179e-3    7.617e-3
m_bcg_s=1e-2     1.19656e-2   7.61689e-2   7.617e-2
```
(implied HEAD constant: 1.0000e-06; correct 6.366e-07 for m_bcg_s=1e-3)

## Fix
Initialise both constants in the constructor with the existing helpers. The Hernquist and NFW expressions in the helpers were checked against M a/(2 pi r (r+a)^3) and M/(4 pi m(c) r (r+rs)^2).

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: injected mass 1.19655e-2 (HEAD) and 7.6179e-3 (patched) for m_bcg_s = 1e-3, expected 7.617e-3.
