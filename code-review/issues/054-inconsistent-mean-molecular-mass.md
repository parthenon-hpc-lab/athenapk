# 054: Mean molecular mass uses two different mass units (hydrogen mass and atomic mass unit)
- Severity: Low
- Status: Confirmed (code trace)
- Location: src/hydro/hydro.cpp:528, src/pgen/cluster/agn_triggering.cpp:79
- Affects: Spitzer conduction, AGN triggering
- Changes results: yes, slightly (Spitzer conductivity by about 2 %, AGN triggering temperatures by 0.8 %)
- Patch: [054-inconsistent-mean-molecular-mass.patch](054-inconsistent-mean-molecular-mass.patch)

## Problem
```c++
      pkg->AddParam<>("mbar", mu * units.atomic_mass_unit());
      // Following convention in the astro community, we're using mh as unit for the mean
      // molecular weight
      pkg->AddParam<>("mbar_over_kb", mu * units.mh() / units.k_boltzmann());
```
#54 ("use mh instead of amu for temp conversion") changed the temperature conversion to m_H = 1.007947 amu, but `mbar` (used by Spitzer conduction only) and the AGN triggering still use the atomic mass unit.

## Impact
The temperature in Spitzer conduction and AGN triggering is 0.8 % lower than the temperature everywhere else in the code for the same p and rho. With T^(5/2), the Spitzer conductivity is about 2 % too low, and a cold gas threshold in AGN triggering does not correspond to the same threshold in cooling, clips or history output.

## Evidence
Code trace: all uses of `mbar`, `mbar_over_kb` and `mean_molecular_mass_`, and commit 85a2aec1 (#54). (1.007947)^(5/2) = 1.020.

## Fix
Use `units.mh()` in both places.
