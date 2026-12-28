# Compiler warnings and single-precision builds

This record describes the work on branch `pgrete/no-warn` to make `src/` compile without
warnings, including with `PARTHENON_SINGLE_PRECISION=ON`. It is meant to be sufficient to
continue the work without the original session. The work was done with AI assistance
(Claude Code), which needs to be disclosed in the pull request. Rename this file to
include the PR number once it is known (see [CONTRIBUTING](../../CONTRIBUTING.md)).

## Status

As of 2026-12-28, based on AthenaPK `86c5eb66` and Parthenon `e299e2c1` (`v26.10`):

- `src/` compiles without warnings with GCC, Clang, and nvcc in double and single
  precision.
- All 44 double-precision regression tests pass on GPUs (short and extended).
- Clang with single precision does not build because of an error in Parthenon itself.
- Most regression tests fail in single precision, some of them for reasons other than
  tight test bounds. See [Single precision](#single-precision).
- **The changes are not committed.** They exist only in the working tree, so they need to
  be committed (or exported with `git diff`, plus the untracked files) before continuing
  elsewhere. `cmake/Warnings.cmake`, `AGENTS.md`, and this file are untracked.

## Goal and ground rules

The request was to

- fix all compiler warnings in `src/` but not in `external/`, including those that only
  appear in single precision,
- mark fixes that are not trivial or may affect results for manual review, with a comment
  explaining the complexity,
- pay special attention to overflows for large MeshBlocks or large block counts, and
- check with the flags in [`cmake/Warnings.cmake`](../../cmake/Warnings.cmake) treated as
  errors.

For testing: use the short suite while iterating and run all tests only at the end,
following the [CI setup](../../.github/workflows/ci.yml) with two GPUs and no GPU tests in
parallel. Single-precision failures caused by small differences in the results can be
ignored because the test bounds were only ever checked in double precision.

## Changes

### Build system

- `CMakeLists.txt` includes `cmake/Warnings.cmake` and calls
  `project_set_warnings(athenaPK)`. The options are `AthenaPK_ENABLE_WARNINGS` (default
  `ON`) and `AthenaPK_WARNINGS_AS_ERRORS` (default `OFF`).
- Parthenon is added with `add_subdirectory(... SYSTEM)` for CMake >= 3.25, so that
  headers from Parthenon, Kokkos, and openPMD do not trigger the AthenaPK warnings. With
  older CMake versions, warnings from these headers remain and warnings as errors is not
  usable.
- `cmake/Warnings.cmake` also detects nvcc if Kokkos redirects `g++` to `nvcc_wrapper`
  (`Kokkos_ENABLE_CUDA` with a GNU compiler). `Kokkos_CXX_COMPILER_ID` is not visible in
  the root scope, so `-Wextra-semi` was still passed to nvcc before.

### Source code

47 files in `src/` changed. Most changes do not alter behavior: unused parameters and
variables, shadowed names, initializer order, signed/unsigned loop indices, and missing
`override`. The following are worth knowing when reading the diff:

- `AdiabaticHydroEOS` and `AdiabaticGLMMHDEOS` are `final`, which resolves Clang's
  non-virtual destructor warning without adding a virtual destructor to device code.
- Some unused reads of `Params` were removed (e.g., `units` in the turbulence problem
  generator). `Param<T>()` throws if the entry is missing, so these reads were implicit
  checks. The explicit check for `Fluid::glmmhd` in the magnetic tower is still there.
- `min_cooling_timestep_` was removed from `TabularCooling`. It was never set or used.
- An empty task region in `AddSTSTasks` was removed.
- `z0` in the turbulence problem generator is still read because it is documented, but it
  has no effect.

### Places for manual review

Marked with `MANUAL REVIEW` in the code (`grep -rn "MANUAL REVIEW" src`):

| Location | Reason |
| --- | --- |
| `particles/particles_utils.cpp`, `InjectParticles` | New check that a MeshBlock has less than 2^31 cells. Injection counts, flattened cell indices, and Parthenon swarm indices are 32-bit. |
| `particles/tracers/tracers.cpp`, `SeedInitialTracers` | New check that the number of initial tracers per block fits in an `int`. For example, 512^3 cells with 16 tracers per cell overflowed before. |
| `utils/few_modes_ft.cpp`, `SetPhases` | The logical grid size grows with 2^level and was cast to `int` for the modulo. It is 64-bit now. |
| `pgen/cluster/hydrostatic_equilibrium_sphere.cpp` | The number of radial points is `int` throughout (it was a mix of `unsigned int` and `int`), with an overflow check. |
| `hydro/srcterms/tabular_cooling.cpp` | `d_e_err` could be read uninitialized if the first subcycle attempt was invalid at the minimum step. It is initialized to 0 now, which should not change results. |
| `pgen/cluster/jet_coords.hpp` | The `JetCoords` constructor was host-only but was called on device through a default argument in `RemoveParticles`. It is `KOKKOS_INLINE_FUNCTION` now. |
| `self_gravity/self_gravity.cpp` | Suppresses `-Waggressive-loop-optimizations` for one Parthenon header. See [Upstream](#upstream-parthenon). |

### Single-precision fixes

- `std::min`/`std::max` with mixed `double` and `Real` arguments in `InjectParticles` did
  not compile.
- `mu` and `mu_e` were stored as `double` but read as `Real`, which aborted at runtime.
- `ang_2 == -999.9` and `ang_3 == -999.9` were never true in single precision, so the
  automatic wave angles were not used in `linear_wave`, `linear_wave_mhd`, and `cpaw`.
  This resulted, e.g., in a negative `tlim`.

None of these change double-precision results.

## Verification

### Builds

All configurations used `AthenaPK_WARNINGS_AS_ERRORS=ON` and `AthenaPK_ENABLE_TESTING=ON`,
and a `Release` build unless noted. Compilers were GCC 13.3, Clang 23, and nvcc 12.8 (with
GCC as host compiler).

| Build | Additional options | Result |
| --- | --- | --- |
| GCC, double and single | `Kokkos_ARCH_ZEN2=ON` | clean |
| GCC, double, `Debug` | `Kokkos_ARCH_ZEN2=ON` | clean |
| GCC, double, no MPI | `PARTHENON_DISABLE_{MPI,HDF5,OPENPMD}=ON` | clean |
| Clang, double | `CMAKE_CXX_COMPILER=clang++-23` | clean |
| Clang, single | `CMAKE_CXX_COMPILER=clang++-23` | `src/` clean, build fails in Parthenon |
| CUDA, double and single | `Kokkos_ENABLE_CUDA=ON`, `Kokkos_ARCH_AMPERE80=ON` | clean (including nvcc's own warnings in the build log) |

Single-precision builds add `PARTHENON_SINGLE_PRECISION=ON`.

Warnings from nvcc itself are not turned into errors if Kokkos redirects `g++` to
`nvcc_wrapper`, because `-Werror=all-warnings` is only understood by `nvcc_wrapper` and
targets without Kokkos still use plain `g++`. For CUDA builds the build log needs to be
checked in addition to the exit code.

### Double precision

- **Regression tests:** 14 of 14 short and 30 of 30 extended tests pass with the final
  CUDA build.
- **Comparison with the original code:** 25 short CPU runs with GCC gave bitwise
  identical output before and after the changes. They cover the hydro and MHD Riemann
  solvers, first-order flux correction, diffusion with and without RKL2, cooling with
  subcycling and the Townsend scheme, self-gravity, turbulence, tracers, and the cluster
  setup including AGN feedback and triggering. One more case (`sod.in` with LLF) aborts
  with negative pressure before and after.
- **CPU:** the `turbulence` and `cluster_ito_tracers` regression tests fail on the CPU
  for the original code as well, with the same differences. Several longer tests ran into
  the time limit on the CPU and were only completed on GPUs.

The full suite can be repeated with (once per label pair, as in CI)

```sh
export CTEST_OUTPUT_ON_FAILURE=1 OMPI_MCA_mpi_common_cuda_event_max=1000
export CUDA_VISIBLE_DEVICES=0,1
for suite in short extended; do
  for parallel in serial mpi; do
    ctest --test-dir build -L "^${suite}$" -L "^${parallel}$" \
      --no-tests=error --timeout 3600
  done
done
```

In contrast to CI, the `serial` tests also used the build with MPI. The suite takes about
70 minutes on two A100s. Do not start several MPI tests at once: Open MPI 5 binds the
ranks of each `mpiexec` call to the same first cores, which caused spurious timeouts.

### Single precision

With the CUDA build, only `diffusion_linwave3d` and `field_loop` pass (serial and MPI).
The other tests fail for these reasons:

| Tests | Cause | Type |
| --- | --- | --- |
| `riemann_hydro`, `convergence`, `mhd_convergence`, `performance` | Only the `wenoz` configurations abort with negative density or pressure. The likely cause is `epsL = 1e-42`, which is a denormal number in single precision. | open |
| `cluster_*` (except cooling) | `code_mass_cgs = 2e47` exceeds the single-precision range (3.4e38) and becomes `inf`. In addition, `stellar_mass` and the other history reductions in `cluster.cpp` are stored as `double` but read as `Real`. | open |
| `cluster_tabular_cooling` | The check for an evenly spaced table uses a relative tolerance of 1e-8. | precision limit |
| `jeans`, `jeans_multigrid`, `gravity_slab` | The solver tolerances of 1e-10 and 1e-11 are not reached. Some solves end with `nan`, which was not investigated. | precision limit, partly open |
| `turbulence`, `tracer_mass_fluxes`, `particle_advection` | Tracers require double precision and abort with an explicit error. | by design |
| `diffusion`, `aniso_therm_cond_*`, `lw_implode_symmetry` | The runs complete but miss the test bounds. | assumed precision, not investigated |

## Open items

### Before merging

1. Review the places listed [above](#places-for-manual-review).
2. Replace `PR XXX` in [`CHANGELOG.md`](../../CHANGELOG.md) and rename this file.
3. Fix the usage comment in `cmake/Warnings.cmake`, which still refers to
   `cmake/ProjectWarnings.cmake`.
4. Decide if CI should use `AthenaPK_WARNINGS_AS_ERRORS=ON`. The workflow is unchanged.
5. Run the pinned `pre-commit` hooks. clang-format 20.1.8 and cpplint 2.0.2 were run
   directly on the changed files in `src/` and passed.

### Upstream (Parthenon)

- `src/interface/swarm_comms.cpp:51-62` narrows `double` to `float` in initializer lists,
  which is an error with Clang in single precision.
- `src/solvers/internal_prolongation.hpp:160`: GCC 13.3 reports "iteration 1 invokes
  undefined behavior" at `-O3`. Results of the `jeans` problem agree to roundoff between
  Release and Debug builds, so this is likely a false positive. If it is resolved
  upstream, the suppression in `self_gravity.cpp` can be removed.

### Existing problems that were not changed

- `LocalReduceAGNExtent` in `pgen/cluster/cluster_reductions.cpp` compares with the
  captured `max_r2` (always 0) and then overwrites `max_r2_team`, so it can return an
  extent that is too small. It should compare with `max_r2_team`.
- The default `gamma` in `pgen/rand_blast.cpp` is `5 / 3`, which is 1 due to integer
  division.

### Possible follow-up for single precision

- Choose a `wenoz` epsilon that depends on the precision and leaves double-precision
  results unchanged.
- Use `static_cast<Real>(0.0)` (or `Real(0.0)`) for the history reductions in
  `cluster.cpp`, and keep the unit conversions in double precision.
- Make the cooling table and gravity solver tolerances depend on the precision, and find
  the origin of the `nan` in the gravity solves.
