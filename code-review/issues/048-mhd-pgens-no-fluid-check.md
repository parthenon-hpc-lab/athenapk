# 048: MHD problem generators write magnetic fields out of bounds if `hydro/fluid` is not `glmmhd`
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/orszag_tang.cpp:52, src/pgen/cpaw.cpp:289, src/pgen/linear_wave_mhd.cpp:425, src/pgen/field_loop.cpp:309, src/pgen/rand_blast.cpp:141, src/pgen/diffusion.cpp:35
- Affects: `orszag_tang`, `cpaw`, `linear_wave_mhd`, `field_loop`, `rand_blast` and `diffusion` with iprob 21 and 22 with `hydro/fluid = euler`, which is the default if `fluid` is not set
- Changes results: no
- Patch: [048-mhd-pgens-no-fluid-check.patch](048-mhd-pgens-no-fluid-check.patch)

## Problem
These problem generators access `IB1` to `IB3` of `cons` without checking that the variables exist. With `fluid = euler`, `cons` has 5 components. `diffusion` does have a check, but the list of problems

```
(iprob == 0 || iprob == 1 || iprob == 2 || iprob == 10 || iprob == 20 || iprob == 40)
```

omits the ring diffusion in the x2-x3 (21) and x3-x1 (22) plane, which set the magnetic field like 20.

## Impact
Leaving out `fluid = glmmhd` in an input file results in heap corruption and a segfault (or potentially a silently wrong run) rather than an error message.

## Evidence
`-i inputs/orszag_tang.in hydro/fluid=euler hydro/riemann=hllc` (64^2 cells):

- HEAD: segmentation fault. With bounds checks: `out of bounds access label=("cons") with indices [0,0,0,5,0,3,3] but extents [1,1,1,5,1,22,22]`
- patched: `The orszag_tang problem generator requires hydro/fluid=glmmhd.`

`-i inputs/diffusion.in hydro/fluid=euler problem/diffusion/iprob=21`:

- HEAD with bounds checks: `out of bounds access label=("cons") with indices [0,0,0,6,0,2,2] but extents [1,1,1,5,1,20,20]`
- patched: `Selected iprob for diffusion pgen requires MHD enabled.`

## Fix
Add an explicit check to each problem generator and the missing cases to `diffusion`.
