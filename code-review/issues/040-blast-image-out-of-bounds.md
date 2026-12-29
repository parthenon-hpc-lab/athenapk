# 040: `blast` reads beyond the input image and shifts it by up to one pixel
- Severity: Medium
- Status: Confirmed (run)
- Location: src/pgen/blast.cpp:162
- Affects: `blast` with `input_image` if any block is (at least) as fine as the image
- Changes results: yes for runs with input image (shift by at most one pixel)
- Patch: [040-blast-image-out-of-bounds.patch](040-blast-image-out-of-bounds.patch)

## Problem
The pixel for a cell is searched in the list of pixel **centers**:

```
auto x_idx = std::distance(image_x.begin(),
    std::upper_bound(image_x.begin(), image_x.end(), coords.Xc<1>(i)));
```

`upper_bound` returns the first pixel whose center is right of the cell center. This is the wrong pixel for cells in the right half of a pixel (or exactly at its center). For cells right of the last center, the index is `img_nx1`, i.e., beyond the end of the row. Same for y.

## Impact
If the resolution of the mesh is equal to or higher than the one of the image, the last column contains data of the next row and the top row(s) contain data beyond the end of the image. The rest is shifted by one pixel for equal resolution. The shipped example (1024x1536 pixels) is not affected as its finest level has 512x768 cells, but one additional level is sufficient.

## Evidence
16x16 pixels image with the right half set, 16x16 cells, density of the bottom and top row:

- HEAD, bottom: `1 1 1 1 1 1 1 2 2 2 2 2 2 2 2 1`
- HEAD, top: `1 2 1 2 2 2 2 1 1 1 1 1 1 2 2 2` (unrelated memory)
- patched, both: `1 1 1 1 1 1 1 1 2 2 2 2 2 2 2 2`

The shipped image on a uniform 1024x1536 mesh with bounds checks: `out of bounds access label=("image_data") with indices [...,1,1024] but extents [...,1536,1024]`. Repro: `040-blast-image-out-of-bounds.repro.sh`.

## Fix
Calculate the index of the pixel that contains the cell center and clamp it to the valid range.
