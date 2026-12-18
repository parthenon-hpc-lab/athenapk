# AthenaPK

AthenaPK: a performance portable version based on [Athena++](https://github.com/PrincetonUniversity/athena),  [Parthenon](https://github.com/parthenon-hpc-lab/parthenon) and [Kokkos](https://github.com/kokkos/kokkos).

[Documentation site](https://parthenon-hpc-lab.github.io/athenapk/) · [Documentation in this checkout](docs/README.md)

## Overview

It is highly recommended to only use AthenaPK with the Kokkos and Parthenon versions that are provided by the submodules (see [building](#building-athenapk)) and to build everything (AthenaPK, Parthenon, and Kokkos) together from source.
Neither other versions or nor using preinstalled Parthenon/Kokkos libraries have been tested.

Current features include
- first, second, and third order (magneto)hydrodynamics with
  - RK1, RK2, RK3, VL2 integrators
  - piecewise constant (DC), piecewise linear (PLM), piecewise parabolic (PPM), WENO3, LimO3, and WENOZ reconstruction
  - HLLE (hydro and MHD), HLLC (hydro), and HLLD (MHD) Riemann solvers
  - adiabatic equation of state
  - MHD based on hyperbolic divergence cleaning following Dedner+ 2002
  - diffusion processes
    - isotropic and anisotropic thermal conduction
    - viscosity
    - resistivity
  - diffusion integrator
    - unsplit
    - operator-split, second-order RKL2 supertimestepping
  - optically thin cooling based on tabulated cooling tables with either Townsend 2009 exact integration or operator-split subcycling
  - tracer particles (advected via velocity interpolcation, Monte Carlo/flux based, or Ito; multiple populations; dynamic injection/removal)
  - self-gravity (via geometric multigrid)
- static and adaptive mesh refinement
- problem generators for
  - linear waves
  - circularly polarized Alfven wave
  - blast wave
  - Kelvin-Helmholtz instability
  - field loop advection
  - Orszag Tang vortex
  - cloud-in-wind/cloud crushing
  - turbulence (with stochastic forcing via an Ornstein-Uhlenbeck process)

Latest performance results for various methods on a single Nvidia Ampere A100 can be found [here](https://github.com/parthenon-hpc-lab/athenapk/actions/workflows/ci.yml).

## Getting in touch

If you
* encounter a bug or problem,
* have a feature request,
* would like to contribute, or
* have a general question or comment

please either
- start a [discussion](https://github.com/parthenon-hpc-lab/athenapk/discussions) (preferred for general usage related questions), or
- open an issue/merge request (preferred for code/development related items), or
- contact us in the AthenaPK channel on matrix.org [#AthenaPK:matrix.org](https://app.element.io/#/room/#AthenaPK:matrix.org)

## Getting started

Follow the [Sod quickstart](docs/start/sod.md) to build AthenaPK on a CPU, run a shock
tube, and plot the density. The [restart exercise](docs/start/restart.md) shows how
to resume that run from a checkpoint.

### Installation

#### Dependencies

##### Required

* CMake 3.22 or greater
* C++20 compatible compiler
* Parthenon (using the submodule version provided by AthenaPK)
* Kokkos (using the submodule version provided by AthenaPK)

##### Optional

* MPI
* OpenMP (for host parallelism. Note that MPI is the recommended option for on-node parallelism.)
* HDF5 (for outputs)
* OpenPMD and ADIOS2 (for outputs, recommended future standard but no `yt` support yet. Can be disabled via `PARTHENON_DISABLE_OPENPMD=ON` during configure)
* Python3 (for regressions tests with numpy, scipy, matplotlib, unyt, and h5py modules)
* Ascent (for in situ visualization and analysis)

#### Building AthenaPK

Obtain all (AthenaPK, Parthenon, and Kokkos) sources

    git clone https://github.com/parthenon-hpc-lab/athenapk.git athenapk
    cd athenapk

    # get submodules (mainly Kokkos and Parthenon)
    git submodule init
    git submodule update

The [quickstart build instructions](docs/start/sod.md#build-athenapk) configure a
serial CPU build in `build-host`. The [Parthenon build guide](https://parthenon-hpc-lab.github.io/parthenon/v26.10/src/building.html)
describes additional build options.

For an optimized build, select the `Kokkos_ARCH_...` setting for the target system.
See the [Kokkos architecture keywords](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html#keywords-arch).

If CMake has trouble finding HDF5, set `-DHDF5_ROOT=/path/to/local/hdf5` at configure time.
An MPI build requires a parallel HDF5 installation for HDF5 output.

For example, build for Intel Skylake CPUs with NVIDIA Ampere A100 GPUs and the default MPI support.

    cmake -S. -Bbuild-gpu -DKokkos_ARCH_SKX=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE80=ON
    # now build with
    cd build-gpu && make
    # or alternatively build with
    cmake --build build-gpu

#### Run AthenaPK

The [problem-generator catalog](docs/standard_pgen.md) lists example input files and
diagnostics. See the [runtime reference](docs/user/runtime.md) for input syntax and
command-line overrides.

    # From the repository root, enter the build directory and run a linear wave test
    cd build-host
    ./bin/athenaPK -i ../inputs/linear_wave3d.in

    # to run a convergence test:
    for M in 16 32 64 128; do
      export N=$M;
      ./bin/athenaPK -i ../inputs/linear_wave3d.in parthenon/meshblock/nx1=$((2*N)) parthenon/meshblock/nx2=$N parthenon/meshblock/nx3=$N parthenon/mesh/nx1=$((2*M)) parthenon/mesh/nx2=$M parthenon/mesh/nx3=$M
    done

    # and check the resulting errors
    cat linearwave-errors.dat

#### Data Analysis

See [outputs, restart, and analysis](docs/user/outputs.md) for HDF5 and openPMD readers,
history files, checkpoints, and Ascent. The [Sod quickstart plot](docs/start/sod.md#plot-the-density)
shows how to read an AthenaPK snapshot with yt.
