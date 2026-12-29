# 096: `inputs/shattering.in` contains an absolute path of a development container
- Severity: Low
- Status: Confirmed (run)
- Location: inputs/shattering.in:64
- Affects: users of the example input
- Changes results: no
- Patch: [096-shattering-input-absolute-path.patch](096-shattering-input-absolute-path.patch)

## Problem
`table_filename = /workspaces/athenapk/inputs/cooling_tables/schure.cooling_1.0Z`

## Impact
The example doesn't run out of the box.

## Evidence
`Input file '/workspaces/athenapk/inputs/cooling_tables/schure.cooling_1.0Z' could not be opened`

## Fix
Use the bare file name like the other example inputs (inputs/cloud.in, inputs/cluster/*.in). Users still need to copy the table or adjust the path.
