# 032: Temperature in the turbulence history file is outdated
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/turbulence.cpp:63,80
- Affects: Turbulence runs with calc_temperature=true and history output
- Changes results: no (diagnostic only)
- Patch: [032-turb-hst-temperature-stale.patch](032-turb-hst-temperature-stale.patch)

## Problem
The history function sums the `temperature` field, which is only filled in UserWorkBeforeOutput(). Parthenon does not call that for history outputs (outputs.cpp:578, `file_type != "hst"`).

## Impact
The column is 0 at t=0 (if the hst block comes first) and then shows the value from the last hdf5/restart output, i.e. a step function lagging behind the simulation.

## Evidence
turbulence.in at 32^3, gamma=1.6666, accel_rms=5, units set, hst dt=0.02, hdf5 dt=0.1:

| t | before | after |
|---|---|---|
| 0 | 0 | 7.98210e+06 |
| 0.020 | 7.98210e+06 | 7.98214e+06 |
| 0.061 | 7.98210e+06 | 7.98334e+06 |
| 0.081 | 7.98210e+06 | 7.98500e+06 |
| 0.103 | 7.98210e+06 | 7.98803e+06 |
| 0.107 | 7.98803e+06 | 7.98877e+06 |

## Fix
Calculate the temperature from prim in the history function.
