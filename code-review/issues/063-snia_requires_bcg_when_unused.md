# 063: Cluster runs without a BCG abort by default because of SNIA feedback that is not in use
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cluster/snia_feedback.cpp:45-46
- Affects: cluster runs with `which_bcg_g = NONE` (the default) that do not set `snia_feedback/disabled = true`
- Changes results: no
- Patch: [063-snia_requires_bcg_when_unused.patch](063-snia_requires_bcg_when_unused.patch)

## Problem
`disabled` defaults to false and both rates default to 0. The source term treats zero rates as "off" (line 74), but the constructor still requires a BCG.

## Impact
A minimal cluster input fails with "BCG must be defined for SNIA Feedback to be enabled" although SNIA feedback was never requested. All shipped inputs work around it with `disabled = True`.

## Evidence
Before/after driver: `../repro/verify_all.repro.sh` (section "BCG / gravity defaults"); binaries are pristine HEAD and HEAD + this patch only.
cooling.in with `snia_feedback/disabled=false`: HEAD rc=134 with the message above, patched rc=0.

## Fix
Require the BCG only if one of the rates is non-zero.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: before/after behavior reproduced.
