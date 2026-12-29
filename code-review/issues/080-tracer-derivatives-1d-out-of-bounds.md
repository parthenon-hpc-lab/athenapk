# 080: Tracer derivative fields (`div_v`, `rot_v`, gradients) take x2 derivatives on 1D meshes and read other variables' memory

- Severity: Low
- Status: Confirmed (run)
- Location: src/particles/tracers/tracers.hpp:73-74 and :114 (`AddCellDerivatives`)
- Affects: 1D runs with `tracers_fields` containing div_v, rot_v, grad_pressure_*, grad_B2_* or tens_B_*
- Changes results: only in 1D, where the values are wrong today
- Patch: [080-tracer-derivatives-1d-out-of-bounds.patch](080-tracer-derivatives-1d-out-of-bounds.patch)

## Problem
    } else if (dir == 1) {
      return (prim(b, v, k, j + 1, i) - prim(b, v, k, j - 1, i)) / (2.0 * dx[1]);

The x3 derivative is guarded by `ndim == 3`, the x2 derivative is not guarded. In 1D `j +- 1` is outside of the
array and ends up in the neighboring components.

## Impact
Finite, plausible looking but wrong values of `div_v` and `rot_v`, and NaN in `grad_pressure_y`. The docs do
not exclude 1D.

## Evidence
sod.in with tracers (080-tracer-derivatives-1d-out-of-bounds.repro.sh/.py), t = 0.1, 2560 tracers, compared
to a finite difference of the velocity in the output:

    HEAD   div_v  max error 0.464;    rot_v 0.08 .. 0.707 (exact: 0); grad_pressure_y NaN for 470 tracers
    patch  div_v  max error 2.8e-14;  rot_v 0;                        grad_pressure_y 0, no NaN

## Fix
Guard x2 with `ndim > 1`, like x3.
