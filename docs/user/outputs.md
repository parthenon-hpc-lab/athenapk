# Outputs, restart, and analysis

## Configure outputs

Add one `<parthenon/output#>` block per output stream, with a unique integer in place
of `#`. This example writes primitive HDF5 snapshots every `0.025` code time units
and a plain-text history record every 10 cycles.

```ini
<parthenon/output0>
file_type = hdf5
id = prim
variables = prim
dt = 0.025

<parthenon/output1>
file_type = hst
id = history
dn = 10
```

| Key | Type and default | What it controls |
| --- | --- | --- |
| `file_type` | String, required for an active block | Output format, such as `hdf5`, `rst`, `hst`, or `openpmd`. |
| `id` | String, `out#` | Stream name in filenames. The example creates `parthenon.prim.00000.phdf` and `parthenon.history.hst` when using the default filename prefix. |
| `dt`, `dn` | Real in code time units and integer cycles | Choose at most one nonnegative periodic cadence. `dn` defaults to `-1`. With neither cadence nor `times` specified, `dt` defaults to `tlim`. Use a finite cadence for runs without a finite `tlim`. |
| `times` | List of reals, empty | Write at specified simulation times. Remove this key and set `dt` and `dn` both negative to disable a stream. |
| `variables` | List of strings, empty | Fields to write for analysis, for example `prim, cons` for primitive and conserved variables. Restart streams select the required state automatically. |
| `swarms`, `swarm_variables`, `<swarm>_variables` | Lists of strings, empty | Choose particle populations and fields for analysis streams. See the [tracer output example](../input.md#output-configuration). |
| `use_final_label` | Boolean, `true` | Use `final` in place of the last numeric index for formats that write a final snapshot. |

Choose the prefix with `<parthenon/job>/problem_id`. Keep numeric outputs and final
outputs in separate run directories when comparing runs. The [Parthenon output reference](https://parthenon-hpc-lab.github.io/parthenon/v26.10/src/outputs.html)
covers additional triggers and format-specific settings.

## Choose a format and reader

| Input setting | What you get | Tools and requirements |
| --- | --- | --- |
| `file_type = hdf5` | `.phdf` files for field snapshots and optional tracer data | Enable HDF5 at build time. Released yt 4.4 and later read AthenaPK fields. Open the companion `.xdmf` file in [ParaView](https://www.paraview.org/) or [VisIt](https://visit-dav.github.io/visit-website/). |
| `file_type = rst` | `.rhdf` checkpoints with state for resuming the simulation | Enable HDF5 at build time. Use `athenaPK -r <file>` to resume. yt can read mesh fields for inspection. |
| `file_type = hst` | `.hst` text time series of reductions such as mass and kinetic energy | Read with a text editor or a table reader such as NumPy. MHD runs also enroll magnetic energy and a divergence diagnostic. |
| `file_type = openpmd` | `.bp` directories via ADIOS2 BP5 | Build with openPMD and ADIOS2 support (`PARTHENON_DISABLE_OPENPMD=OFF`). Use the openPMD Python tools or a BP5-capable reader. Set `output_type = restart` for checkpoints or `output_type = data` for a selected subset. |
| `file_type = ascent` | In situ analysis and visualization | Configure with `PARTHENON_ENABLE_ASCENT=ON` and provide an Ascent actions file. |

The [Sod plot](../start/sod.md#plot-the-density) shows how to load a `.phdf` file with
`yt.load`. For tracer data, use a reader with particle support, such as Parthenon's
HDF5 Python tools or VisIt with swarm XDMF enabled. yt's Parthenon reader currently
supports the mesh data in HDF5 files. [yt reader details](https://yt-project.org/doc/examining/loading_data.html#parthenon-data),
[Parthenon analysis tools](https://parthenon-hpc-lab.github.io/parthenon/v26.10/src/outputs.html#python-scripts)

For direct access to AthenaPK arrays, the bundled `parthenon_tools` Python package
provides `phdf.phdf(filename).Get("prim")`. See the
[conduction regression](../../tst/regression/test_suites/aniso_therm_cond_ring_conv/aniso_therm_cond_ring_conv.py)
for an example.

For openPMD files, use `openpmd-api` or `openpmd-viewer` in Python. ParaView and VisIt
also offer native BP5 readers. For large openPMD files in VisIt, AthenaPK users have
used the parallel [openPMD VisIt reader](https://github.com/BenWibking/openpmd-visit-reader).

## Restart a simulation

Schedule checkpoints with a dedicated `rst` block for HDF5 or a restart-type
openPMD block. An ordinary `.phdf` snapshot can contain just the fields selected for
analysis. Pass a `.rhdf` file or a restart-capable openPMD output to `-r`.

```bash
athenaPK -r parthenon.checkpoint.final.rhdf parthenon/time/tlim=0.4
```

The checkpoint carries the input settings. You can overlay a file with `-i` and
override individual parameters on the command line after that. Common updates
include extending `tlim` and changing the output cadence. Keep the executable,
physics setup, and field layout compatible with the checkpoint. Refer to the
[worked Sod restart](../start/restart.md) for a complete example using two run
directories.
