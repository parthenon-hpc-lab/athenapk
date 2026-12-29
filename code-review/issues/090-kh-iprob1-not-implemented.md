# 090: `kh` documents `iprob = 1`, which is not implemented
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/kh.cpp:14, src/pgen/kh.cpp:65, src/pgen/kh.cpp:256
- Affects: `kh` with `iprob = 1`
- Changes results: no
- Patch: [090-kh-iprob1-not-implemented.patch](090-kh-iprob1-not-implemented.patch)

## Problem
The file header lists "iprob=1: slip surface with random perturbations" and a comment introduces it, but the branch was not ported from Athena++.

## Impact
The run fails with `Unknow iprob for KHI pgen.`

## Evidence
`-i inputs/kh-shear-lecoanet_2d.in problem/kh/iprob=1` fails with the message above, with the patch it lists the supported values.

## Fix
Mark as not implemented and improve the error message.
