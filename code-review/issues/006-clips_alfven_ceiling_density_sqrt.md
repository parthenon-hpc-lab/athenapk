# 006: The Alfven-speed ceiling clip sets the density to sqrt(B^2/vA_ceil^2) instead of B^2/vA_ceil^2
- Severity: High
- Status: Confirmed (run)
- Location: src/pgen/cluster/cluster_clips.cpp:137
- Affects: MHD cluster runs that set `problem/cluster/clips/vAceil` (with `clip_r > 0`)
- Changes results: yes, for every run in which the vA clip triggers; no existing test covers it
- Patch: [006-clips_alfven_ceiling_density_sqrt.patch](006-clips_alfven_ceiling_density_sqrt.patch)

## Problem
With v_A^2 = B^2/rho (Heaviside-Lorentz, as used four lines above) the density that yields v_A = vAceil is `B2 / vAceil2`. The code has a spurious square root:
```c++
const Real va2 = (B2 / rho);
if (va2 > vAceil2) {
  // Increase the density to match the alfven velocity ceiling
  const Real rho_new = std::sqrt(B2 / vAceil2);
```
The expression is dimensionally wrong, so the outcome depends on the chosen code units.

## Impact
With rho_need = B^2/vAceil^2 in code units: rho_need < 1 gives too much added mass (vA far below the ceiling), rho_need > 1 gives too little (the ceiling is not enforced), and for rho_need > 1 and rho > sqrt(rho_need) the "ceiling" *removes* mass, which raises vA. `added_vAceil_mass` in the history is consistent with the wrong density, so it does not expose the problem.

## Evidence
`bash 006-clips_alfven_ceiling_density_sqrt.repro.sh <binary> <workdir>` (uniform gas, uniform Bx, one cycle):
```
HEAD
rho0=0.01 B=1   vA0=10.0  vAceil=5  -> rho after clip 0.2  (needed 0.04),  vA after clip 2.236   added mass  1.52
rho0=4    B=100 vA0=50.0  vAceil=10 -> rho after clip 10   (needed 100),   vA after clip 31.62   added mass  48.0
rho0=2    B=2.9 vA0=2.051 vAceil=2  -> rho after clip 1.45 (needed 2.103), vA after clip 2.408   added mass -4.40
patched
0.04 / vA 5;  100 / vA 10;  2.103 / vA 2   added mass 0.24, 768, 0.82
```

## Fix
Drop the square root. Overlaps textually (adjacent lines) with `clips_stale_velocity_after_density_raise.patch`; both are needed. Runs that used `vAceil` should be re-examined.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: all numbers above are reproduced.
