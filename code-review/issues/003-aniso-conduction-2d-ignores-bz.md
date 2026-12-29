# 003: Anisotropic conduction in 1D/2D ignores Bz when normalizing the field direction
- Severity: High
- Status: Confirmed (run)
- Location: src/hydro/diffusion/conduction.cpp:335, src/hydro/diffusion/conduction.cpp:431
- Affects: 1D and 2D runs with anisotropic conduction and an out-of-plane magnetic field
- Changes results: yes, for the affected setups
- Patch: [003-aniso-conduction-2d-ignores-bz.patch](003-aniso-conduction-2d-ignores-bz.patch)

## Problem
```c++
          const auto Bz =
              ndim >= 3 ? 0.5 * (prim(IB3, k, j, i - 1) + prim(IB3, k, j, i)) : 0.0;
          auto Bmag = std::sqrt(SQR(Bx) + SQR(By) + SQR(Bz));
```
In 2D, derivatives with respect to z vanish, but Bz does not. It is part of |B| and thus of the unit vector b = B/|B|.

## Impact
The in-plane components of b are too large, and the in-plane heat flux is overestimated by |B|^2/(Bx^2 + By^2). For Bx = Bz that is a factor of 2. For a mostly out-of-plane field, for which the in-plane conduction should be almost suppressed, the error is unbounded. The timestep estimate (`EstimateConductionTimestep`) uses the full |B|, so the explicit integration can additionally exceed the stability limit.

## Evidence
Out-of-plane limit for a field along the direction of the temperature gradient, i.e., By = 0. The heat flux is proportional to b_x^2:

| Bx, Bz | b_x^2 in the code (2D) | correct (and 3D) |
|---|---|---|
| 1, 1 | 1 | 0.5 |
| 1, 3 | 1 | 0.1 |
| 0.1, 1 | 1 | 0.0099 |

Runs: temperature step with anisotropic conduction (`diffusion.in`, 64 cells along the gradient, field at 45 degrees to it, tlim = 0.1). `iprob=0` (gradient along x1, B in the x1-x2 plane) and `iprob=1` (gradient along x2, B in the x2-x3 plane, i.e., out-of-plane component) are the same problem rotated by one axis and have to give the same profile:

| | max abs(T_iprob1 - T_iprob0) | ratio of the central gradients |
|---|---|---|
| HEAD | 0.168 (step height: 2) | 0.715 (too much diffusion) |
| patched | 1.8e-15 | 1.000 |

## Fix
Always use Bz. The derivative terms in z remain restricted to 3D.
