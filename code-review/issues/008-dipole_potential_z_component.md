# 008: The z component of the dipole vector potential is identically zero (mx*y - mx*y)
- Severity: High
- Status: Confirmed (run)
- Location: src/pgen/cluster.cpp:621
- Affects: cluster MHD runs with `dipole_b_field/init_dipole_b_field=true` and a non-zero mx or my
- Changes results: yes, for dipoles that are not aligned with z
- Patch: [008-dipole_potential_z_component.patch](008-dipole_potential_z_component.patch)

## Problem
A = m x r / (4 pi r^3), but `const Real m_cross_r_z = mx * y - mx * y;` should be `mx * y - my * x`.

## Impact
Any dipole with an x or y component is initialised with a wrong field: still (discretely) divergence free, so nothing flags it. Dipoles along z are unaffected.

## Evidence
Before/after driver: `../repro/verify_all.repro.sh` (section "dipole"); binaries are pristine HEAD and HEAD + this patch only.
m=(1,2,0), 32^3, relative L1 error of B versus the analytic dipole for 0.4<r<0.9:
```
          Bx      By      Bz
HEAD      1.0015  1.0018  0.0162
patched   0.0208  0.0270  0.0162
```

## Fix
Correct the last term of the cross product. No alternatives.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: relative error of Bx and By is 1.00 at HEAD and 0.02 to 0.03 with the patches.
