# 077: The first output of a run contains `grav_phi = 0` and `grav_rhs = 0` instead of the potential of the initial state

- Severity: Low
- Status: Confirmed (run)
- Location: src/self_gravity/self_gravity_driver.cpp:162-172 (`AddStepStartTasks`)
- Affects: everyone analysing `grav_phi` or `grav_rhs` in the t = 0 dump
- Changes results: no (only the content of the first output)
- Patch: none (see Fix)

## Problem
The potential is first computed in the task list of the first step. Parthenon writes the initial output
before that (`pouts->MakeOutputs` ahead of the main loop), when the derived fields still hold their
initial zeros. docs/self_gravity.md ("Output and restart") recommends `grav_phi` and `grav_rhs` for
analysis and does not mention the exception.

## Impact
A zero potential in the initial dump looks like valid data. An energy budget (W = 1/2 sum rho phi V) or a
comparison to an analytic potential at t = 0 is silently wrong.

## Evidence
`athenaPK -i inputs/jeans.in parthenon/mesh/nx1=64 parthenon/time/nlim=20 parthenon/output1/id=jeansdef`:

    parthenon.jeansdef.00000.phdf  t=0      grav_phi range [0.0, 0.0]
    parthenon.jeansdef.final.phdf  t=0.469  grav_phi range [-2.746e-06, 2.746e-06]

Same in 1D and 2D. The density perturbation is present in both dumps.

## Fix
No patch, as it needs a design decision. Options: (a) solve once from a package `UserWorkBeforeLoopMesh`
callback (as the tracers do for their first fill) with a `TaskCollection` from `AddSolvePoissonTasks`, and
set `stepped` there, so that the first step reuses it at no extra cost. Note that this callback also runs
on restarts, where this would be correct as well. (b) Document that the first dump has no potential.
