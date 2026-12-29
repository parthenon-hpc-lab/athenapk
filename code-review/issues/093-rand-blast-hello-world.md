# 093: `rand_blast` prints a leftover "Hello world"
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/rand_blast.cpp:110, src/main.cpp:117
- Affects: all `rand_blast` runs
- Changes results: no
- Patch: [093-rand-blast-hello-world.patch](093-rand-blast-hello-world.patch)

## Problem
`rand_blast::ProblemInitPackageData` only contains `std::cout << "Hello world" << std::endl;` (on every rank).

## Impact
Cosmetic.

## Evidence
Log of `-i inputs/rand_blast.in`: one `Hello world` at startup. Patched binary builds.

## Fix
Remove the function and its registration.
