# Change and resume a run

Use the serial HDF5 build from the [Sod quickstart](sod.md). Start from the repository
root in a shell, and use separate directories for the checkpoint and resumed runs.

## Write a checkpoint

Arguments after `-i <file>` can override settings with `block/key=value`. The last
slash separates the block from the key, so `parthenon/time/tlim=0.2` sets `tlim` in
`<parthenon/time>`. Add a new output block on the command line to write restart files.

```bash
mkdir -p build-host/runs/sod-checkpoint build-host/runs/sod-resume
(
  cd build-host/runs/sod-checkpoint
  ../../bin/athenaPK -i ../../../inputs/sod.in \
    parthenon/time/tlim=0.2 \
    parthenon/output1/file_type=rst \
    parthenon/output1/id=checkpoint \
    parthenon/output1/dt=0.1
)
```

The log reports `time=2.00e-01`. The run writes `parthenon.checkpoint.final.rhdf`,
which contains the mesh, simulation state, and input parameters. The original
output block still writes `.phdf` snapshots for analysis.

## Resume from the checkpoint

Use `-r` to read the `.rhdf` file. Override `tlim` to continue to time $0.4$.

```bash
(
  cd build-host/runs/sod-resume
  ../../bin/athenaPK -r ../sod-checkpoint/parthenon.checkpoint.final.rhdf \
    parthenon/time/tlim=0.4
)
```

The log continues from the earlier run's time and cycle count. The resumed run
reaches `4.00e-01` and writes `parthenon.prim.final.phdf` in `build-host/runs/sod-resume`.

The [output and restart reference](../user/outputs.md#restart-a-simulation) describes
input overrides, file formats, and how to select a checkpoint for a longer run.
