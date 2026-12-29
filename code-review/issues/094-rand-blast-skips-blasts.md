# 094: `rand_blast` drops blasts if several fall into one timestep
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/rand_blast.cpp:65
- Affects: `rand_blast` with timesteps larger than 1.25e-3, i.e., low resolution (below approx. 64^3)
- Changes results: only if blasts were dropped
- Patch: [094-rand-blast-skips-blasts.patch](094-rand-blast-skips-blasts.patch)

## Problem
The loop that searches for the blast in the interval [t, t + dt) stops at the first match. The next step starts at t + dt, so that further blasts in the interval are lost.

## Impact
Less energy is injected than intended. This only happens before the first blast, as the timestep is much smaller afterwards.

## Evidence
32^3 cells: the first step (dt = 2.64e-3) includes the blasts at 1.25e-3 and 2.5e-3. The total energy after the step is 1.361e-02 with HEAD (one blast) and 1.861e-02 with the patch. 16^3: the first step of 5.29e-3 includes 4 blasts.

## Fix
Apply all blasts in the interval.
