# 086: Time rescaling of `cloud` and `shattering` aborts for output blocks without `dt`
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cloud.cpp:124, src/pgen/shattering.cpp:168
- Affects: `cloud` with `rescale_code_time_to_tcc = true` and `shattering` (default) with cycle or list based outputs
- Changes results: no
- Patch: [086-cloud-rescale-requires-output-dt.patch](086-cloud-rescale-requires-output-dt.patch)

## Problem
The rescaling loops over all `parthenon/output*` blocks and calls `pin->GetReal(block_name, "dt")`. `dt` is optional in Parthenon: outputs can also be controlled by `dn` (cycles) or `times`.

## Impact
A valid input file with a `dn` based output fails at startup.

## Evidence
`inputs/cloud.in` with a single output block with `dn = 5` and no `dt`:

- HEAD: `Parameter name 'dt' not found in block 'parthenon/output0'`
- patched: runs

## Fix
Skip blocks without `dt`. Not changed: values in `times` are not rescaled.
