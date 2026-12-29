# 076: The cluster_ito_tracers test relaxes the tolerance for tracer positions but not for the gas fields sampled there, so it fails with another compiler or architecture

- Severity: Low
- Status: Confirmed (run)
- Location: tst/regression/test_suites/cluster_ito_tracers/cluster_ito_tracers.py:21, tst/regression/test_suites/cluster_tracers/cluster_tracers.py:125
- Affects: developers running the extended suite on a machine other than the one that created `ref_data.pkl`
- Changes results: no (test only)
- Patch: [076-cluster-ito-tracers-test-tolerance.patch](076-cluster-ito-tracers-test-tolerance.patch)

## Problem
Ito positions are "smooth functions of the gas fluxes, hence a round-off budget like the gas's", and the test
allows 1e-9 for them. The velocity, density etc. interpolated to these positions are still compared with
`rtol=1e-8, atol=1e-12`, so a permitted shift of the position fails the test through the fields.

## Impact
False alarm in the extended suite. (cluster_tracers itself passes: Monte Carlo positions are cell centers.)

## Evidence
Pristine HEAD, GCC -O3 -march=znver2, 168 tracers, compared with ref_data.pkl:

    swarm.z  max difference 1.10e-11   (allowed: 1e-9)
    vel_z    max difference 1.01e-11 for one tracer with |vel_z| = 3.2e-4, max |vel_z| = 0.56   -> TEST FAIL
    everything else within tolerance; restarted and uninterrupted run show the same difference

With the patch, `run_test.py --analyze` on the same output passes.

## Fix
Make the absolute tolerance of the fields a class attribute as well and set it to 1e-9 for the Ito variant.

## Independent verification
Re-run separately: the test fails at HEAD (vel_z, 1.0e-11) and passes with the combined patches, excluding the two that change random draws.
