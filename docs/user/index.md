# User guide

- [Runtime parameters](runtime.md) covers input syntax, overrides, problem selection,
  mesh, AMR, time stepping, and the settings shared with Parthenon.
- [Outputs, restart, and analysis](outputs.md) covers snapshot, checkpoint, and history
  settings and the available readers.
- [Standard problem generators](../standard_pgen.md) lists the built-in setups, input
  decks, and diagnostics.
- [Solver and physics settings](../input.md) covers methods and options used with
  [code units](../units.md), [self-gravity](../self_gravity.md),
  [cluster simulations](../cluster.md), and [driven turbulence](../turbulence.md).

The Parthenon version bundled with this checkout is `v26.10`. Its reference covers
[input blocks](https://parthenon-hpc-lab.github.io/parthenon/v26.10/src/inputs.html),
[mesh refinement](https://parthenon-hpc-lab.github.io/parthenon/v26.10/src/amr.html), and
[output and restart](https://parthenon-hpc-lab.github.io/parthenon/v26.10/src/outputs.html).

```{toctree}
:hidden:

runtime
outputs
../input
../units
../standard_pgen
../self_gravity
../cluster
../turbulence
```
