# 031: Fixed-rate magnetic tower adds the wrong energy because it uses the not yet updated prim magnetic field
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cluster/magnetic_tower.cpp:127
- Affects: Runs with problem/cluster/magnetic_tower/fixed_field_rate != 0. Purely power-scaled towers are not affected as AGNFeedback syncs prim right before.
- Changes results: yes (only for fixed_field_rate != 0)
- Patch: [031-tower-energy-uses-stale-prim.patch](031-tower-energy-uses-stale-prim.patch)

## Problem
```
cons(IB1, k, j, i) += b_x; ...
cons(IEN, k, j, i) += prim(IB1, k, j, i) * b_x + ... + 0.5 * (b_x * b_x + ...);
```
The energy change of `cons` is `B_cons . b + b^2/2`. In the unsplit source, `cons` already holds the flux update from the step start, whereas `prim` still holds the previous stage state (for vl2 stage 2 this includes half of the tower injected in stage 1). If AGN power is also on, `prim` additionally misses the field just added by PowerSrcTerm.

## Impact
The mismatch `(B_prim - B_cons).b` ends up as spurious heating (or cooling). It is first order in dt, i.e. it depends on the time step, and is largest while the field builds up.

## Evidence
`inputs/cluster/magnetic_tower.in` (riemann=none, gas at rest, so all added energy must be magnetic) with fixed_power=0 initial_field=0 fixed_field_rate=1000:

| cycles | dME/dE before | after |
|---|---|---|
| 2 | 0.5387 | 1.0000 |
| 8 | 0.6883 | 1.0000 |

i.e. after two cycles 46% of the added total energy is spurious heat. With all patches of this area applied together, the suites cluster_magnetic_tower, cluster_agn_triggering, cluster_hydro_agn_feedback and cluster_tracers pass (serial).

## Fix
Compute the energy change from the field in cons before adding the increment. prim is no longer needed in AddSrcTerm.
