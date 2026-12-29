# 067: The AGN triggering file gets one duplicate line per mesh partition
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cluster/agn_triggering.cpp:492
- Affects: agn_triggering/write_to_file=true with more than one partition on rank 0 (packs_per_rank > 1 or pack_size > 0)
- Changes results: no
- Patch: [067-agn-triggering-file-duplicate-lines.patch](067-agn-triggering-file-duplicate-lines.patch)

## Problem
AGNTriggeringFinalizeTriggering() is called for each partition (hydro_driver.cpp:406) and appends the (already globally reduced) values each time.

## Impact
Diagnostic file contains repeated entries, e.g. a time integral over the file is wrong by the number of partitions.

## Evidence
agn_triggering.in write_to_file=true packs_per_rank=3 nlim=2: 6 lines (each repeated 3 times) before, 2 lines after the fix.

## Fix
Only write for the partition containing the first block of the rank.
