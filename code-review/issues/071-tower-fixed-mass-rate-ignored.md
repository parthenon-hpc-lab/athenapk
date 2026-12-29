# 071: fixed_mass_rate of the magnetic tower is silently ignored if fixed_field_rate is zero
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cluster/magnetic_tower.cpp:248
- Affects: Runs setting problem/cluster/magnetic_tower/fixed_mass_rate without fixed_field_rate
- Changes results: only for runs that set fixed_mass_rate but not fixed_field_rate
- Patch: [071-tower-fixed-mass-rate-ignored.patch](071-tower-fixed-mass-rate-ignored.patch)

## Problem
```
if (fixed_field_rate_ != 0) {
  AddSrcTerm(fixed_field_rate_ * beta_dt, fixed_mass_rate_ * beta_dt, md, tm);
}
```
AddSrcTerm itself supports mass-only injection (it returns early only if both are zero).

## Impact
The requested mass injection does not happen and there is no message.

## Evidence
magnetic_tower.in with fixed_power=0 fixed_field_rate=0 fixed_mass_rate=1 nlim=2: the total mass stays at 1.1820460714 before; after the fix it grows by 1.4796e-3 in dt=1.4796e-3, i.e. at rate 1.

## Fix
Also call AddSrcTerm if only the mass rate is set. Alternatively fail explicitly if mass-only injection is unwanted.
