# 041: `mag_field_angle = oblique` of the `cloud` problem gives a purely transverse field
- Severity: Medium
- Status: Confirmed (calculation)
- Location: src/pgen/cloud.cpp:81
- Affects: MHD `cloud` runs with `mag_field_angle = oblique`
- Changes results: yes for those runs, once fixed
- Patch: none (see Fix)

## Problem
The wind is along x2 (`IM2`, inflow at inner x2). `aligned` sets By and `transverse` sets Bx. `oblique` sets

```
Bx = B / std::sqrt(5.0);
Bz = 2 * Bx;
```

i.e., B = (B/sqrt(5)) (1, 0, 2) with no component along the wind.

## Impact
cos(angle) between B and the wind is By/|B| = 0, i.e., the angle is 90 degrees and identical to `transverse`. As the cloud is spherical, `oblique` is the `transverse` setup rotated by 63.4 degrees around the wind axis. A user who compares field orientations gets two runs of the same physical setup.

## Evidence
Direct evaluation of the lines above. inputs/cloud.in describes the parameter as "B field direction relative to inflow for MHD run". The other two options are consistent with that. The components look like they were taken from a setup with a different wind direction.

## Fix
No patch, as the intended geometry needs to be decided: which component is along the wind, i.e., `By = B/sqrt(5), Bx = 2 By` (63.4 degrees) or `By = 2 Bx` (26.6 degrees). No boundary changes are needed as `InflowWindX2` already handles all three components.
