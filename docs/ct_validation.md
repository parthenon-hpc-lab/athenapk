# Running CT and GLM validation tests

<!-- This file was made in part with generative AI -->

This guide lists the native CT-contact (`ctmhd`), UCT-HLLD (`ucthlldmhd`),
Euler wave, and selected GLM regression tests, how to run them, and reference
runtimes. For equations, initialization, supported configurations and limitations,
see [constrained transport](constrained_transport.md).

The examples assume compiled, test-enabled builds in `build-host` (CPU serial),
`build-mpi` (CPU MPI), and `build-gpu-v100` (GPU). Substitute your own build
directory names and run commands from the repository root in a suitable
CPU/GPU allocation and runtime environment.

## 1. Available tests and commands

CTest launches Parthenon's regression runner, which uses AthenaPK's suite
definitions to run simulations and analyze their outputs. A suite is one CTest
entry containing multiple simulations: `ct_mhd`, for example, contains 56 cases
covering both CT solvers in 1D/2D/3D, smooth-wave convergence, block layouts,
SMR/AMR, and shock-problem smoke tests.

List registered tests without running them:

```bash
ctest --test-dir build-host -N
ctest --test-dir build-gpu-v100 -N -R 'ct_mhd'
```

`-R` selects names by regular expression; `^` and `$` anchor an exact match.
The `regression_test:` entries use one process. The
`regression_mpi_test:` entries launch two MPI ranks; do not prefix CTest itself
with `mpirun` or `srun -n 2`.

### CPU CT tests

```bash
# Fourteen expected configuration rejections; the suite should pass.
ctest --test-dir build-host -R '^regression_test:ct_invalid_config$' \
  -j1 --timeout 14400 --output-on-failure

# Fifty-six CT cases, one CPU process.
ctest --test-dir build-host -R '^regression_test:ct_mhd$' \
  -j1 --timeout 14400 --output-on-failure

# The same suite using two MPI ranks; reserve at least two CPU slots.
ctest --test-dir build-mpi -R '^regression_mpi_test:ct_mhd$' \
  -j1 --timeout 14400 --output-on-failure
```

### GPU CT tests

Reserve one GPU for the single-process entry or two GPUs for the MPI entry.
The GPU MPI registration maps devices by MPI rank.

```bash
ctest --test-dir build-gpu-v100 -R '^regression_test:ct_mhd$' \
  -j1 --timeout 14400 --output-on-failure

ctest --test-dir build-gpu-v100 -R '^regression_mpi_test:ct_mhd$' \
  -j1 --timeout 14400 --output-on-failure
```

### Euler and GLM tests

`convergence` checks the preserved Euler wave problem.
`mhd_convergence` checks GLM magnetic waves; `diffusion_linwave3d` checks
slow-wave diffusion; `field_loop` checks GLM field-loop evolution.

```bash
ctest --test-dir build-host -R '^regression_test:convergence$' \
  -j1 --timeout 14400 --output-on-failure

ctest --test-dir build-host \
  -R '^regression_test:(field_loop|mhd_convergence|diffusion_linwave3d)$' \
  -j1 --timeout 14400 --output-on-failure
```

The recorded GPU validation used the following selections:

```bash
# Euler convergence on one GPU.
ctest --test-dir build-gpu-v100 -R '^regression_test:convergence$' \
  -j1 --timeout 14400 --output-on-failure

# Three GLM suites, run sequentially on two GPUs.
ctest --test-dir build-gpu-v100 \
  -R '^regression_mpi_test:(field_loop|mhd_convergence|diffusion_linwave3d)$' \
  -j1 --timeout 14400 --output-on-failure
```

Each selected suite has its own four-hour CTest deadline, not a four-hour budget
shared by all selected suites. This is separate from Parthenon's internal
communication timeout. The commands run suites sequentially; do not run concurrent
CTest invocations in the same build directory because logs and outputs overlap.
Rerunning a suite replaces its previous output directory.

## 2. Reading the results

Each suite writes `validation_summary.txt` under
`<build>/tst/regression/outputs/<suite>/`; MPI suite directories have an
`_mpi` suffix. For example:

```bash
less build-host/tst/regression/outputs/ct_mhd/validation_summary.txt
less build-mpi/tst/regression/outputs/ct_mhd_mpi/validation_summary.txt
less build-gpu-v100/tst/regression/outputs/mhd_convergence_mpi/validation_summary.txt
```

The summary lists cases, measurements, acceptance thresholds and elapsed time.
`PASS`/`FAIL` lines are acceptance checks; `INFO` lines are informational.
Only **PASSED** indicates successful completion of the required analysis.
**FAILED** and **INCOMPLETE** are not passes; interruption or timeout can leave
an incomplete report. Reports are generated during fresh test runs.

CTest logs are in `<build>/Testing/Temporary/LastTest.log` (or `.tmp` while
running). Use `-V` for verbose output when diagnosing failures.

### What the checks establish

- CT smooth waves: volume-normalized component L1 errors and RMS-L1 (the norm of
  component L1 errors, not a pointwise RMS). Require decreasing errors and finest
  order >1.5. Report component orders too; zero-error components have undefined
  orders. Inspect approach to second order rather than treating 1.5 as the claim.
- CT layout checks: RMS-L1 difference divided by the larger error <5%, not bitwise
  identity. The minimal layout is one block serial and two blocks on two ranks.
- CT divergence: calculate the active-dimension discrete divergence directly from
  raw PHDF face fields, not from a cell-centered visualization. Require
  `max(dx1)*max(abs(div_face(B)))/B_ref < 2e-11`, using `B_ref=1e-3` for field loops
  and 1 otherwise. Reports include absolute/normalized initial and worst saved
  values, times and coordinates. History definitions are documented separately
  in the feature guide and must not be interchanged with this normalization.
- Coarse/fine initialization: compare each coarse face-cell magnetic flux to the
  sum over fine subfaces. Area coverage uses rtol `2e-12`, atol `1e-15`; normalized
  flux mismatch must be <`2e-11`. The summary states the scale and absolute mismatch.
- Divergence preservation: report the increase in domain-maximum absolute
  divergence from initialization. This is informational and is not a pointwise
  difference between cells on changing AMR hierarchies. Only saved times are checked.
- CT conservation: drift `max(abs(Q(t)-Q(0)))/max(abs(Q(0)),1) < 2e-11` for periodic
  mass/energy cases. With energy correction enabled, total-energy drift is reported
  but not required to vanish. Positivity and mass conservation remain gates.
- CT 1D, SMR/AMR and smoke cases: require constant normal B, changing transverse B,
  exercised coarse/fine interfaces, startup refinement, remeshing during advection,
  and finite positive density/pressure, as applicable to each group.
- Euler convergence: retain the legacy VL2/PLM N64 RMS-L1 limit `1.547584e-8`
  and report component errors and observed orders.
- GLM waves: require finite component errors, decreasing conserved and magnetic
  aggregate errors, finest order >0.75 for RK1/DC and >1.5 otherwise. These are
  convergence gates, not a new absolute-error calibration or a higher-order claim.
- GLM field loop: require finite histories/primitive states, positive density,
  pressure and magnetic energy. Energy retention and GLM `relDivB` are informational;
  no CT roundoff-divergence tolerance is imposed.
- GLM diffusion: fit the positive `MaxAbsV2` history to the existing analytic slow-
  mode decay model. Preserve relative rate-error limits 0.22 at N16 and 0.05 at N32.

## 3. Recorded results and approximate runtimes

All nine configurations below passed with the expected case counts on
2026-11-03. CPU runs used HPCC development/compute CPUs; GPU runs used V100-class
GPUs. These wall times are planning estimates, not scaling benchmarks:
hardware, load, affinity, communication and mesh layout affect runtime.

| Suite and configuration | Cases | CTest wall time | Outcome |
|---|---:|---:|---|
| CT, CPU serial | 56 | 42m25s | Passed |
| CT, CPU two-rank MPI | 56 | 1h10m51s | Passed |
| CT, one GPU | 56 | 14m07s | Passed |
| CT, two GPUs | 56 | 23m04s | Passed |
| Unsupported configurations, CPU serial | 14 | 1.43s | Passed |
| Euler convergence, one GPU | 40 | 2m02s | Passed |
| GLM magnetic-wave convergence, two GPUs | 48 | 3m52s | Passed |
| GLM slow-wave diffusion, two GPUs | 2 | 6.67s | Passed |
| GLM field loop, two GPUs | 12 | 1m12s | Passed |

These results cover the selected configurations, not every possible CT or GLM
setup. Other checkouts and environments require their own validation.
