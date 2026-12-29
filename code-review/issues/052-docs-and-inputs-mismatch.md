# 052: Documentation of source callbacks, ghost zones and custom timestep does not match the code
- Severity: Low
- Status: Confirmed (code trace)
- Location: docs/user_pgen.md:80, docs/user_pgen.md:95, docs/user_pgen.md:115, docs/user_pgen.md:134, docs/input.md:52, inputs/linear_wave1d.in:38
- Affects: authors of problem generators, users
- Changes results: no
- Patch: [052-docs-and-inputs-mismatch.patch](052-docs-and-inputs-mismatch.patch)

## Problem
- The signatures of the unsplit, first order and Strang split source functions miss arguments. All use `SourceFun_t`, i.e., `(MeshData<Real> *md, const SimTime &tm, const Real dt)` (hydro.hpp:32). Code following the documentation does not compile.
- `ProblemEstimateTimestep`: the documentation says that the CFL number is applied to the return value, but it is not (hydro.cpp:1000). A problem relying on it takes a timestep that is too large by 1/cfl.
- The number of ghost zones is set by `parthenon/mesh/nghost`, not by `parthenon/mesh/num_ghost`.
- hydro_agn_feedback.in contains `magnetic_fraction = = 0.0` (parsed as 0, i.e., without effect).
- linear_wave1d.in sets `ix2_bc`/`ox2_bc` twice, and `ix3_bc`/`ox3_bc` never.

## Impact
Mostly inconvenience. The statement on the CFL number can result in an unstable explicit source.

## Evidence
Comparison of the documentation with the referenced code.

## Fix
Adjust documentation and input file. No code change. Additionally (not in the patch): `diffusion/conduction_sat_phi` has no effect for isotropic conduction with a fixed coefficient, which is not documented.
