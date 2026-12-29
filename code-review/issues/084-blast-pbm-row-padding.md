# 084: `blast` rejects valid images whose width is not a multiple of 8, after writing out of bounds
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/blast.cpp:81
- Affects: `blast` with a custom `input_image`
- Changes results: no
- Patch: [084-blast-pbm-row-padding.patch](084-blast-pbm-row-padding.patch)

## Problem
In binary PBM (P4) files each row is padded to a full byte. The reader treats the padding bits as pixels of the next row. The surplus data at the end of the file is written to `image_data(-1, ...)` and so on, before the "sanity check" fails. The format (`P4`) isn't checked.

## Impact
The input file asks to "use your custom file in pbm format". Most custom images fail with the misleading `Number of img_j read doesn't match expected val.` after memory was corrupted.

## Evidence
12x16 pixels image:

- HEAD: aborts with the message above; with bounds checks: `out of bounds access label=("image_data") with indices [...,18446744073709551615,0]`
- patched: image is read correctly

## Fix
Skip the remaining bits of a byte at the end of a row, stop after the last row, and require `P4`. The reader still assumes exactly one comment line.
