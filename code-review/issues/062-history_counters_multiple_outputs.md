# 062: Clip and stellar-mass history counters are reset by whichever history output is written first, so a second history file only shows zeros
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cluster.cpp:300-313
- Affects: cluster runs with more than one `file_type = hst` output block
- Changes results: no for the evolution; history columns only
- Patch: none (see Fix)

## Problem
The history functions for `stellar_mass`, `added_dfloor_mass`, `removed_eceil_energy`, `removed_vceil_energy` and `added_vAceil_mass` return the running count and reset it to 0. Parthenon calls them once per history output block.

## Impact
With two history outputs due at the same time the second reports 0; with different cadences each file holds only part of the total. The FIXME at cluster.cpp:284-291 already notes that counts since the last history output are lost on restart, but not this case.

## Evidence
Two hst outputs, `dfloor=0.1` on uniform rho=0.01, one cycle, column added_dfloor_mass:
```
parthenon.out1.hst  0  0.72
parthenon.prim.hst  0  0
```

## Fix
No patch. Never resetting the counters (reporting cumulative values) would fix this, but changes the meaning of existing columns. Restart support additionally needs a globally reduced value stored as a restartable Param.
