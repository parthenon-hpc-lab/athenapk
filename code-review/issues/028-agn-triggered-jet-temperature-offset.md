# 028: Triggered kinetic jets are hotter than the configured kinetic_jet_temperature
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cluster/agn_feedback.cpp:117,125,130 (v_jet), :208 (mass rate); docs/cluster.md (v_jet equation)
- Affects: Kinetic feedback powered by AGN triggering. Runs using only fixed_power are fine.
- Changes results: yes, if fixed
- Patch: none (see Fix)

## Problem
For triggered feedback the injected mass is `(1 - eps) Mdot` and the energy `eps Mdot c^2`, so the specific energy of the jet gas is `eps c^2 / (1 - eps)` and
`v^2/2 + e = eps c^2 / (1 - eps)`.
The code (and docs) instead use `v^2/2 + (1 - eps) e = eps c^2`. This does not fulfil the condition stated in the docs (rest mass + thermal + kinetic energy = Mdot c^2) as the factor (1 - eps) is missing on the kinetic term. The surplus `eps v^2 / (2 (1 - eps))` goes into heat.
For `fixed_power` the mass rate is `P / (eps c^2)` without the factor (1 - eps), for which the formula used is right up to a factor (1 - eps) in e. The two feeding modes are thus inconsistent with each other.

## Impact
Total energy and mass are correct, but the jet gas temperature is not. The error is a fraction eps of the kinetic energy, which is large compared to the thermal energy of a cold fast jet: 1.43e7 K instead of 1e7 K for the default eps = 1e-3 and 4.4e8 K instead of 1e7 K for eps = 1e-2. A '0 K' jet at eps = 1e-3 is injected at 4.3e6 K.

## Evidence
One cycle in gas at rest without fluxes (hydro_agn_feedback.in, kinetic_jet_temperature=1e7, COLD_GAS triggering without mass removal vs. fixed_power); T from (dE - dM^2/(2 drho))/drho in the jet cells (repro.sh/.py):
```
fixed 1e-3  v_jet=13.69571  T = 9.9900e+06 K
fixed 1e-2  v_jet=43.35500  T = 9.9000e+06 K
trig  1e-3  v_jet=13.69571  T = 1.4299e+07 K
trig  1e-2  v_jet=43.35500  T = 4.4469e+08 K
```
The numbers agree with the formula above.

## Fix
No patch: needs a decision on the convention, and changes the results of production setups. Consistent option: v_jet = sqrt(2 (eps c^2/(1-eps) - e_jet)) together with a fixed_power mass rate of P (1-eps)/(eps c^2), plus matching limits in the checks, docs and the analytic solution of the regression test.
