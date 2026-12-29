# 024: Stellar feedback evaluates its criteria and the removed mass from primitives that are out of sync with the updated state
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/cluster/stellar_feedback.cpp:144-160 (call order: src/hydro/hydro_driver.cpp:605-608)
- Affects: all runs with stellar feedback
- Changes results: yes, for runs with stellar feedback
- Patch: [024-stellar_feedback_stale_prims.patch](024-stellar_feedback_stale_prims.patch)

## Problem
`StellarFeedback::FeedbackSrcTerm` runs as a first-order split source after the final stage's flux and source updates, but before `FillDerived`. `cons` is current while `prim(IDN)` and `prim(IV*)` are those from the start of the stage. If cooling is on, `prim(IPR)` has been updated by the cooling kernel, so the temperature used is P_new/rho_old. The kernel then does `cell_delta_rho = threshold*mbar - prim(IDN)` and adds that to `cons(IDN)`. `ApplyClusterClips`, called right after, does call `ConsToPrim` first.

## Impact
Cells selected by the wrong density/temperature are converted (or missed), and the density ends at threshold + (rho_new - rho_old) instead of at the threshold. The error is of the order of the density change in one stage and is largest in fast-evolving cold gas, which is where this feedback acts.

## Evidence
`bash 024-stellar_feedback_stale_prims.repro.sh <binary> <workdir>` (uniform gas with a compressive velocity perturbation, one cycle, density threshold 0.3; every cell should end at 0.3):
```
HEAD:    rho after feedback: min 0.18297 max 0.41169
patched: rho after feedback: min 0.3 max 0.3 (to 1e-16)
```

## Fix
Call `eos.ConsToPrim` before evaluating the criteria (same approach as the clips). The patch conflicts textually with `stellar_feedback_abort_at_threshold.patch` (adjacent lines); combine by hand. SNIA feedback also uses start-of-stage velocities for the added mass; that is an ordinary first-order splitting error and was not changed.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: before/after behavior reproduced.
