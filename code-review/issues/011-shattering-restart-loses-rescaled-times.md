# 011: Restarted `shattering` runs use the original instead of the rescaled `tlim` and output `dt`
- Severity: High
- Status: Confirmed (run)
- Location: src/pgen/shattering.cpp:164, src/pgen/shattering.cpp:169, src/pgen/shattering.cpp:173, src/pgen/cloud.cpp:120, src/pgen/cloud.cpp:125, src/pgen/cloud.cpp:134
- Affects: all restarts of the `shattering` problem with default settings; `cloud` restarts that override `tlim` or `dt`
- Changes results: no for runs without restart; yes for restarted runs
- Patch: [011-shattering-restart-loses-rescaled-times.patch](011-shattering-restart-loses-rescaled-times.patch)

## Problem
At startup the pgen rescales `tlim` and all output `dt` in `pin` and disables the rescaling for restarts:

```
pin->SetReal("parthenon/time", "tlim", tlim_orig * tlim);
...
// Now disable rescaling of times so that this is done only once and not for restarts
pin->SetBoolean("problem/shattering", "reset_times", false);
```

`ParameterInput::Set*` in the current Parthenon doesn't reset `original_string` of a parameter that came from the input file and was already read (`AddParameter_`, external/parthenon/src/parameter_input.cpp:856), and `Parameter::ToString()` (line 803), which is used to write the input to restart files, prefers `original_string`. Hence:

- `tlim` and `dt` are given in the input file: the restart file contains the **original** values.
- `reset_times` is not given in the input file (it's a default, see inputs/shattering.in and docs/standard_pgen.md): the restart file contains `false`.

The restart therefore neither has rescaled values nor rescales them again.

## Impact
`inputs/shattering.in` stops at tlim = 0.253 in the original run, but any restart runs to tlim = 1.0 and writes output every 0.1 instead of every 0.0253.

For `cloud`, `rescale_code_time_to_tcc = true` must be in the input file, so that both the flag and the times are restored to their original values and rescaled again. This gives the right result by accident, but contradicts the comment in the code: overriding `parthenon/time/tlim` on restart is interpreted in units of t_cc instead of code units.

## Evidence
32^3 cells, 20 cycles, then `-r parthenon.out0.final.rhdf`:

| | original run | restart, HEAD | restart, patched |
|---|---|---|---|
| shattering | tlim=2.53e-01 | tlim=1.00e+00 | tlim=2.53e-01 |
| cloud | tlim=3.64e+00 | tlim=3.64e+00 | tlim=3.64e+00 |
| cloud, `parthenon/time/tlim=5` on restart | - | tlim=9.09e+00 | tlim=5.00e+00 |

## Fix
Remove the parameters before setting them, so that the rescaled values (with full precision) and the disabled flag are written to the restart file. This works independent of whether Parthenon is fixed.

The root cause is in Parthenon and should be fixed there (reset `original_string` in `Set`). Note for that fix:

- `advection`, `linear_wave` and `linear_wave_mhd` (`test = true`) rescale `tlim` unconditionally, i.e., also on restart. They currently only work because the original value is restored, and would rescale twice once Parthenon is fixed.
- `turbulence` also uses `pin->Set*` to save state in the restart file (`state_rng`, `state_dist`, the accel. phases and `*_once_on_restart`, src/pgen/turbulence.cpp:248, 277, 883-896). There, a restart of a restarted run gets the state of the first restart, see [002](002-turbulence-second-restart-state.md).

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: the restart uses tlim = 1.0 (HEAD) and 0.253 (patched).
