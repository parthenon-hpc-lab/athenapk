# 058: Unsupported combinations of fluid, Riemann solver and reconstruction abort with `map::at`
- Severity: Low
- Status: Confirmed (run)
- Location: src/hydro/hydro.cpp:448
- Affects: e.g. `fluid = euler` with `riemann = hlld`
- Changes results: no
- Patch: [058-unsupported-solver-combination-message.patch](058-unsupported-solver-combination-message.patch)

## Problem
The flux function is looked up with `flux_functions.at(...)` without checking that the combination exists.

## Impact
`terminate called after throwing an instance of std::out_of_range, what(): map::at` gives no hint on what is wrong.

## Evidence
`-i inputs/sod.in hydro/riemann=hlld`: `map::at` at HEAD; patched: "Riemann solver 'hlld' is not supported for fluid 'euler' in combination with reconstruction 'plm'."

## Fix
Check for the combination first and name it in the message.
