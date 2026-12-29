# 002: Turbulence: every restart after the first resets the forcing to the state of the first restart file
- Severity: Critical
- Status: Confirmed (run)
- Location: src/pgen/turbulence.cpp:195-224, src/pgen/turbulence.cpp:248, src/pgen/turbulence.cpp:277, src/pgen/turbulence.cpp:893
- Affects: driven turbulence runs that are restarted more than once; `rescale_once_on_restart`/`inject_once_on_restart` with more than one restart
- Changes results: yes, for runs restarted more than once (identical otherwise)
- Patch: [002-turbulence-second-restart-state.patch](002-turbulence-second-restart-state.patch)

## Problem
The state of the forcing (spectral acceleration field `accel_hat_*`, random number generator `state_rng`, distribution `state_dist`) is stored in restart files via `pin->SetReal/SetString` in `UserWorkBeforeOutput`.

Since the refactoring of Parthenon's `ParameterInput`, a parameter that was read from a file keeps its `original_string`, and `Parameter::ToString()` (external/parthenon/src/parameter_input.cpp:803) writes this string to the restart file even if the value was changed by `Set*` afterwards. After a restart, all of the parameters above have been read from a file. Therefore, each subsequent restart file contains the forcing state of the *first* restart file.

The same applies to `rescale_once_on_restart` and `inject_once_on_restart`, which are set to `false` after use "so that it's not parsed again upon second restart".

## Impact
- A chain of restarts (the normal case on clusters with limited wall time) resets the forcing in each restart, and repeats the same sequence of random numbers each time. The forcing jumps and is not the intended Ornstein-Uhlenbeck process. There is no warning.
- The "once" options are executed again in each following restart, i.e., the temperature is reset or blobs are injected repeatedly.

## Evidence
turbulence.in with 16^3 cells, `corr_time=0.05`, fixed dt = 0.01. Chain of 5 + 5 + 5 cycles (two restarts) compared to 15 cycles without a restart:

| | accel_hat_0_0_r in the restart files at cycle 5, 10, 15 | final value without restart | difference in momentum (relative to max.) |
|---|---|---|---|
| HEAD | -0.02839, -0.02839, -0.02839 | -0.41160 | 0.46 |
| patched | -0.02839, -0.13924, -0.41160 | -0.41160 | 0 (bitwise identical) |

`state_rng` behaves in the same way (identical in all three files at HEAD).

Hydro run, first restart with `rescale_once_on_restart=true`, second restart without any option: HEAD rescales in both, the patched version only in the first restart.

The existing tests do not contain a restart from a restarted run.

## Fix
Remove the parameters from `pin` after restoring the state (and prior to resetting the flags), so that the next output adds the current values. Old restart files remain readable, but files written by a restarted run contain the outdated state, which cannot be recovered.

The root cause should also be fixed in Parthenon (`Set*` should reset `original_string`). This patch is independent of that. Before updating Parthenon, note that `advection`, `linear_wave` and `linear_wave_mhd` rescale `tlim` on each start and only work with restarts because of the current behavior, see [011](011-shattering-restart-loses-rescaled-times.md) for the same root cause in other problem generators.

A regression test with two consecutive restarts is recommended.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: the chain of two restarts is bitwise identical to the uninterrupted run with the combined build.
