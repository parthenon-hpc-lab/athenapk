# 010: Magnetic feedback with a tilted donut injects up to twice the requested magnetic power
- Severity: High
- Status: Confirmed (run)
- Location: src/pgen/cluster/magnetic_tower.cpp:184 (ReducePowerContribs) vs. :110 (AddSrcTerm)
- Affects: Magnetic AGN feedback (magnetic_fraction > 0 with fixed or triggered power). Strong for potential_type=donut with jet_theta != 0 (precessing jet); below 1% for the Li tower and the aligned donut at the tested resolution.
- Changes results: yes (all runs with powered magnetic feedback; <1% for Li and aligned donut, large for a tilted donut)
- Patch: [010-tower-power-uses-analytic-field.patch](010-tower-power-uses-analytic-field.patch)

## Problem
The field strength is derived from linear/quadratic energy contributions that are reduced using the **analytic** field,
```
mt.FieldInSimCart(coords.Xc<1>(i), coords.Xc<2>(j), coords.Xc<3>(k), b_x, b_y, b_z);
```
but `AddSrcTerm()` injects the **finite-difference curl** of the potential. The two only agree up to truncation error.
The donut potential `A_h` jumps to zero at `|h| = offset` and `offset + thickness`. Analytically this jump does not contribute (`grad_h A_h x h = 0`), but if the axis is not aligned with a grid axis the Cartesian central differences straddle the jump at different cells for each component and no longer cancel. This leaves O(A/dx) field at the slab edges that is not accounted for in the normalization.

## Impact
donut with offset 0.01, thickness 0.005, l_scale 0.005, dx = 7.8e-4: the injected magnetic energy is 1.5x (jet_theta=0.15, the value in the docs) to 2x (jet_theta=0.4) the requested one, i.e. the configured split of AGN power and the total AGN power are silently wrong.

## Evidence
`inputs/cluster/magnetic_tower.in` (no fluxes) with fixed_field_rate=0 fixed_mass_rate=0 initial_field=0, li_alpha=0, potential_type=donut, donut_offset=0.01, donut_thickness=0.005, l_scale=0.005, nlim=4, `parthenon/output1/data_format=%.14e`; injected energy from the history file (010-tower-power-uses-analytic-field.repro.py <rundir>):

| case | dE/(P t) before | after |
|---|---|---|
| donut jet_theta=0 | 0.9825 | 1.0000 |
| donut jet_theta=0.15 | 1.5277 | 1.0000 |
| donut jet_theta=0.4 | 1.9873 | 1.0000 |
| Li tower (jet_theta=0.2) | 0.9958 | 1.0000 |

With all patches of this area applied together, the suites cluster_magnetic_tower, cluster_agn_triggering, cluster_hydro_agn_feedback and cluster_tracers pass (serial).

## Fix
The reduction uses the same discrete curl as the injection, so the injected energy matches the request to round-off for every potential, tilt and resolution.
The patch fixes only the energy. The tilted donut still contains the spurious edge field (it is divergence-free, but not purely toroidal). Smoothing the slab edges of the potential in h over a few cells would address that, but it changes the model and is a maintainer decision.
The kernel uses a plain nested lambda; it was compiled for the host only, not with nvcc/hip.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: dE/(P t) = 1.9873 (HEAD) and 1.0000 (patched) for jet_theta = 0.4.
