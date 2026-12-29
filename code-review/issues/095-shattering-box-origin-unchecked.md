# 095: `shattering` accepts unit boxes that are not at the origin but places the clouds for [0,1]^3
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/shattering.cpp:49
- Affects: `shattering` with e.g. x1min = -0.5 and x1max = 0.5
- Changes results: no
- Patch: [095-shattering-box-origin-unchecked.patch](095-shattering-box-origin-unchecked.patch)

## Problem
The domain check only compares xmax - xmin with 1, but the cloud positions are hardcoded around (0.5, 0.5, 0.5).

## Impact
For a box centered at 0, which is common for the other problem generators, clouds are cut off at the domain boundary without any message.

## Evidence
32^3 cells: 622 cloud cells for [0,1]^3 and 325 for x1 in [-0.5, 0.5] with HEAD. Patched: `Shattering pgen currently hardcoded to unit box domain [0,1]^3.`

## Fix
Also require xmin = 0.
