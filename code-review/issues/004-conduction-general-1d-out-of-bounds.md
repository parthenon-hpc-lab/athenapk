# 004: Spitzer and anisotropic conduction read out of bounds in 1D and diffuse at a wrong rate
- Severity: High
- Status: Confirmed (run)
- Location: src/hydro/diffusion/conduction.cpp:294 (`ThermalFluxGeneral`)
- Affects: 1D runs with `conduction = anisotropic` or `conduction_coeff = spitzer`
- Changes results: yes, in 1D only
- Patch: [004-conduction-general-1d-out-of-bounds.patch](004-conduction-general-1d-out-of-bounds.patch)

## Problem
The x1 flux calculates dT/dy from `j + 1` and `j - 1` without checking the dimensionality (dT/dz is guarded by `ndim >= 3`). In 1D there are no ghost cells in x2, so these accesses are out of bounds.

## Impact
The bogus dT/dy enters the heat flux via b_x b_y dT/dy (and the magnitude of grad T in the limiter for saturated conduction).

## Evidence
Temperature step (`diffusion.in`, `iprob=0`, Bx = By = 0.707, fixed anisotropic conduction, 64 cells, tlim = 0.1). The solution only depends on x1, thus 1D and 2D have to agree. Compared with the 2D result:

| | max abs(T_1D - T_2D) | T range (2D: 10.0 to 12.0) |
|---|---|---|
| HEAD | 0.41 | 9.72 to 12.32 (new extrema) |
| patched | 1.8e-15 | 10.00 to 12.00 |

A build with Kokkos bounds checks aborts in 1D at HEAD with

`Kokkos::View ERROR: out of bounds access label=("prim") with indices [0,18446744073709551615,1] but extents [1,1,36]` (i.e., j = -1), while the same 1D run without conduction passes.

## Fix
Only calculate dT/dy for `ndim >= 2`. For an exact 1D result, [003](003-aniso-conduction-2d-ignores-bz.md) is required in addition if Bz is not zero.
