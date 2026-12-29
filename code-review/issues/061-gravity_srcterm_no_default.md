# 061: `gravity_srcterm` is documented as on by default but is a mandatory parameter
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cluster.cpp:183-184, docs/cluster.md ("By default, the gravitational profile ... is also used as an accelerating source term")
- Affects: cluster inputs that omit `problem/cluster/gravity/gravity_srcterm`
- Changes results: no
- Patch: [061-gravity_srcterm_no_default.patch](061-gravity_srcterm_no_default.patch)

## Problem
`pin->GetBoolean(...)` has no default, contrary to the documentation.

## Impact
The run aborts at startup.

## Evidence
Before/after driver: `../repro/verify_all.repro.sh` (section "BCG / gravity defaults"); binaries are pristine HEAD and HEAD + this patch only.
hse_def.in without the parameter: HEAD rc=134 "Parameter name 'gravity_srcterm' not found in block 'problem/cluster/gravity'", patched rc=0.

## Fix
`GetOrAddBoolean(..., true)`. Alternative: correct the documentation.

## Independent verification
Re-run separately from the original finding, with an independent build of HEAD and with the build of all patches combined: before/after behavior reproduced.
