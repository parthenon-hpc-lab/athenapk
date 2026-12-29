# 007: Cluster clips keep the pre-floor velocity after raising the density, so the velocity ceiling removes far too much energy
- Severity: High
- Status: Confirmed (run)
- Location: src/pgen/cluster/cluster_clips.cpp:100-101 and 139-140 (consequence at 120-122 and 146-151)
- Affects: cluster runs combining `clips/dfloor` with `clips/vceil` or `clips/Tceil`, or `vAceil` with `Tceil`
- Changes results: yes, for runs in which more than one of these clips triggers in the same cell
- Patch: [007-clips_stale_velocity_after_density_raise.patch](007-clips_stale_velocity_after_density_raise.patch)

## Problem
Raising the density changes only `cons(IDN)` and `prim(IDN)`. Momentum and total energy stay fixed, so the actual velocity is M/rho_new, but `prim(IV*)` and `prim(IPR)` keep the old values. The following clip then uses
```c++
const Real v2 = SQR(prim(IV1..3));                                   // old velocity
const Real removed_energy = 0.5 * prim(IDN, k, j, i) * (v2 - vceil2); // new density
cons(IEN, k, j, i) -= removed_energy;
```
while the kinetic energy really contained in `cons` is only 0.5*M^2/dfloor. The generic floor in `ConsToPrim` recomputes velocity and pressure after flooring the density, i.e., the clips deviate from the convention used elsewhere.

## Impact
Low-density, fast cells (AGN jets, the target of these clips) lose up to rho_new/rho_old times the energy they should, which drives the internal energy down or negative: a crash, or a silent reset to the pressure/temperature floor if one is set. `removed_vceil_energy` is over-reported. After a density raise by `vAceil`, the temperature ceiling is evaluated with the stale pressure and is not enforced.

## Evidence
Before/after driver: `../repro/verify_all.repro.sh` (section "clips"); binaries are pristine HEAD and HEAD + this patch only.
Uniform gas rho=0.01, ux=10, P=1, `clip_r=5 dfloor=0.1 vceil=5` (true velocity after flooring: 1, i.e., below the ceiling):
```
HEAD:    rc=134  "Got negative pressure. Consider enabling first-order flux correction ..."
patched: rc=0, tot-E 16.0 -> 16.0, KE 4.0 -> 0.4, added_dfloor_mass 0.72, removed_vceil_energy 0
```

## Fix
Call `eos.ConsToPrim` after each density change (it is already called at the top of the kernel). Alternative: raise the density at fixed velocity, but that adds kinetic energy and differs from the global floor. Overlaps textually with `clips_alfven_ceiling_density_sqrt.patch`.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: HEAD aborts with negative pressure, the combined build conserves the total energy (16.0).
