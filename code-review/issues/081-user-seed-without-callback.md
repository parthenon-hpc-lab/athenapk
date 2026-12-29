# 081: `initial_seed_method = user` calls an empty function if the problem generator sets no seeding callback

- Severity: Low
- Status: Confirmed (run)
- Location: src/particles/tracers/tracers.cpp:670, src/main.cpp:35
- Affects: `tracers/initial_seed_method = user` with any of the problem generators in the repository (none sets the callback)
- Changes results: no
- Patch: [081-user-seed-without-callback.patch](081-user-seed-without-callback.patch)

## Problem
`ProblemSeedInitialTracers` is a `std::function` that is `nullptr` by default. It is called without a check.

## Impact
The run aborts with an uninformative message.

## Evidence
`athenaPK -i inputs/sod.in parthenon/time/nlim=1 tracers/enabled=true tracers/initial_seed_method=user`

    HEAD   terminate called after throwing an instance of 'std::bad_function_call'
    patch  ### PARTHENON ERROR ... tracers/initial_seed_method=user requires a problem generator that sets
           ProblemSeedInitialTracers.

## Fix
Check the callback and fail with a clear message.
