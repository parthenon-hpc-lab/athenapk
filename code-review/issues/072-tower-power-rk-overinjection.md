# 072: rk2 and rk3 over-inject magnetic tower power while the field builds up from zero
- Severity: Low
- Status: Confirmed (run)
- Location: src/hydro/hydro_driver.cpp:428, src/pgen/cluster/magnetic_tower.cpp:276
- Affects: Power-scaled magnetic feedback with integrator rk2 or rk3. vl2 (used in all shipped cluster inputs) and rk1 are correct.
- Changes results: yes, if fixed (rk2/rk3 only)
- Patch: none (see Fix)

## Problem
The linear/quadratic contributions are reduced once at the beginning of stage 1 (`if ((stage == 1) && ...)`), from B^n. In later rk2/rk3 stages the update starts from a state that already contains tower field from earlier stages, but the field strength for `beta_dt * power` is still solved for relative to B^n. The missing cross term adds energy. For rk2 and B^n = 0 it is `sqrt(0.5) P dt`, i.e. a predicted factor of 1.707.

## Impact
Over-injection of a factor 1.7 (rk2) and 2.0 (rk3) in the first cycle. The relative error per cycle scales as P dt / E_B and decays once the existing tower field dominates.

## Evidence
magnetic_tower.in, Li tower, fixed_power only, initial_field=0, riemann=none; cumulative dE/(P t), unpatched:

| integrator | 1 cycle | 4 cycles | 16 cycles |
|---|---|---|---|
| vl2, rk1 | 0.994 | 0.996 | 0.997 |
| rk2 | 1.697 | 1.247 | 1.088 |
| rk3 | 1.971 | 1.338 | 1.118 |

## Fix
No patch: needs a design decision. Options: redo the reduction right before the source in every stage using cons (an additional global reduction per stage), apply the tower as a split source in the last stage, or restrict magnetic power feedback to vl2/rk1 with an explicit error.
