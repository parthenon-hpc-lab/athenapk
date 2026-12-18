# Run and plot a Sod shock tube

This example evolves a one-dimensional gas with a pressure and density jump at $x=0.5$.
It uses the bundled [Sod input deck](../../inputs/sod.in) and writes snapshots that you
can plot with yt. A single CPU is enough for the exercise.

## Build AthenaPK

Install Git, CMake 3.22 or later, a C++20 compiler supported by Kokkos, and the serial
HDF5 development library. Use Python 3.12 with `venv` for the plot below. On Ubuntu
24.04, the packages are `git`, `cmake`, `build-essential`, `libhdf5-dev`, and
`python3-venv`.

Clone AthenaPK with its pinned Parthenon and Kokkos submodules. If you already have a
checkout, initialize them with `git submodule update --init` from the repository root.

```bash
git clone https://github.com/parthenon-hpc-lab/athenapk.git
cd athenapk
git submodule update --init
```

From the repository root, configure and build a serial executable with HDF5 output.

```bash
cmake -S . -B build-host -DKokkos_ENABLE_SERIAL=ON \
  -DPARTHENON_DISABLE_MPI=ON -DPARTHENON_DISABLE_HDF5=OFF \
  -DPARTHENON_DISABLE_OPENPMD=ON -DAthenaPK_ENABLE_TESTING=OFF
cmake --build build-host --target athenaPK --parallel 4
```

If CMake finds a parallel HDF5 library, configure a fresh build directory and set
`-DHDF5_ROOT=/path/to/serial/hdf5`. See the
[build options](https://github.com/parthenon-hpc-lab/athenapk#building-athenapk) for MPI
and GPU runs.

## Run the simulation

From the repository root, create a run directory under `build-host` to keep outputs
together.

```bash
mkdir -p build-host/runs/sod
cd build-host/runs/sod
../../bin/athenaPK -i ../../../inputs/sod.in
```

The log ends with `Driver completed.` and reports `time=4.00e-01`. The run writes
17 `.phdf` snapshots, including `parthenon.prim.00000.phdf` for the initial conditions
and `parthenon.prim.final.phdf` for the final state.

| Input block | What it sets in this run |
| --- | --- |
| `<job>` and `<problem/sod>` | Select `sod` and set the left and right density, pressure, velocity, and jump location. |
| `<parthenon/mesh>` and `<parthenon/meshblock>` | Divide the domain $[0,1]$ into 256 cells along `x1`, grouped into four blocks of 64 cells. One cell along each other axis makes this a 1D calculation. The active faces use outflow boundaries. |
| `<hydro>` | Evolve adiabatic hydrodynamics with `gamma=1.4`, the HLLE solver, and piecewise-linear reconstruction. |
| `<parthenon/time>` | Use the `vl2` integrator and stop at `tlim=0.4` or the cycle limit, whichever comes first. |
| `<parthenon/output0>` | Write the primitive state `prim` to HDF5 every `0.025` code time units. The block sets `id=prim`, which appears in the filenames. |

## Plot the density

Stay in `build-host/runs/sod`. Create a Python environment and use yt to read the
snapshot near $t=0.2$, when all three waves are still in the domain.
yt reports its fallback unit scales for this dimensionless example. The plot uses
code units directly.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'yt>=4.4,<5' h5py matplotlib

python - <<'PY'
import matplotlib.pyplot as plt
import numpy as np
import yt

ds = yt.load("parthenon.prim.00008.phdf")
ray = ds.ortho_ray(0, (0.0, 0.0))
x = ray["index", "x"].to_value("code_length")
density = ray["gas", "density"].to_value("code_density")
order = np.argsort(x)

fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
ax.step(x[order], density[order], where="mid")
ax.set(xlabel="x (code length)", ylabel="Density (code units)", xlim=(0, 1))
ax.set_title(f"Sod shock tube at t = {ds.current_time.to_value('code_time'):.2f}")
fig.savefig("sod-density.png", dpi=150)
PY
```

Open `sod-density.png`. From left to right, the density falls smoothly through the
rarefaction, drops at the contact discontinuity near $x=0.69$, and drops again at the
shock near $x=0.85$. The shock has left the domain by $t=0.4$.

![Sod density at t = 0.2, with a rarefaction followed by a contact discontinuity and a shock.](../img/sod_density.png)

The [yt Parthenon reader](https://yt-project.org/doc/examining/loading_data.html#parthenon-data)
maps AthenaPK's primitive density field to `("gas", "density")`. Next, use the same
input deck to [write a checkpoint and resume the run](restart.md).
