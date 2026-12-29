# 012: The extended Dedner source reads out of bounds in 1D and aborts
- Severity: Medium
- Status: Confirmed (run)
- Location: src/hydro/glmmhd/dedner_source.cpp:31
- Affects: 1D MHD runs with `hydro/glmmhd_source = dedner_extended`
- Changes results: yes, for 1D only
- Patch: [012-dedner-extended-1d-out-of-bounds.patch](012-dedner-extended-1d-out-of-bounds.patch)

## Problem
The x3 derivatives are disabled for ndim < 3 via `k_offset = 0`, but there is no equivalent for x2 in 1D, so `j +- 1` is out of bounds.

## Impact
A spurious div B and grad psi enter the momentum and energy equation.

## Evidence
Static 1D state with uniform B (`diffusion.in`, `iprob=10`, nx2 = 1, no diffusion, HLLD+PLM+VL2, 20 cycles), for which the source is zero:

- `glmmhd_source=dedner_plain`: completes
- `glmmhd_source=dedner_extended`, HEAD: aborts with negative pressure in the first cycle
- `glmmhd_source=dedner_extended`, patched: completes; state unchanged (KE = 1.9e-12 as with dedner_plain)
- build with Kokkos bounds checks, HEAD: `out of bounds access label=("prim") with indices [0,1,2] but extents [1,1,36]`

## Fix
Add a `j_offset` following the existing pattern of `k_offset`.
