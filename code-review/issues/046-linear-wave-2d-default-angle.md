# 046: Linear wave and CPAW setups with default angles are not eigenmodes in 1D and 2D
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/linear_wave.cpp:117, src/pgen/linear_wave_mhd.cpp:111, src/pgen/cpaw.cpp:91
- Affects: 1D/2D runs of `linear_wave`, `linear_wave_mhd` and `cpaw` that don't set `ang_2` (and `ang_3` in 1D)
- Changes results: only for 1D/2D runs that rely on the default angles
- Patch: [046-linear-wave-2d-default-angle.patch](046-linear-wave-2d-default-angle.patch)

## Problem
The header and inline comments state that the angles are set automatically ("In 2D/3D this routine automatically sets the wavevector along the domain diagonal"). The default for `ang_2`

```
if (ang_2 == static_cast<Real>(-999.9))
  ang_2 = std::atan(0.5 * (x1size * cos_a3 + x2size * sin_a3) / x3size);
```

ignores whether x3 is an active dimension. In 2D the wave vector and velocity are tilted out of the plane although no gradient along x3 exists on the grid. The same applies to `ang_3` in 1D. This is inherited from Athena++.

## Impact
The initial condition isn't an eigenmode of the 1D/2D system. The L1 error is of the order of the wave amplitude and doesn't converge.

## Evidence
`-i inputs/linear_wave3d.in parthenon/mesh/nx3=1 parthenon/meshblock/nx3=1`, 2N x N cells, amp = 1e-6, RMS L1 error:

| | N=16 | N=32 | N=64 |
|---|---|---|---|
| HEAD | 1.608e-06 | 1.652e-06 | 1.663e-06 |
| HEAD with ang_2=0 | 1.406e-07 | 4.898e-08 | 1.156e-08 |
| patched, default angles | 1.406e-07 | 4.898e-08 | 1.156e-08 |

3D is unchanged (2.025087e-07 before and after).

## Fix
Default to `ang_2 = 0` if nx3 = 1 and to `ang_3 = 0` if nx2 = 1. Explicitly set angles are not modified.
