# 018: Strang split sources are applied with the full timestep twice
- Severity: Medium
- Status: Confirmed (run)
- Location: src/hydro/hydro.cpp:272
- Affects: downstream problem generators using `ProblemSourceStrangSplit` (none in the repository)
- Changes results: no for in-tree problems; yes for downstream users of the callback
- Patch: [018-strang-source-full-dt.patch](018-strang-source-full-dt.patch)

## Problem
`AddSplitSourcesStrang` is called before the first and after the last stage (hydro_driver.cpp:483 and :607), and passes `tm.dt` each time. The comment at the call site says "i.e., a dt/2 update" and docs/user_pgen.md says "AthenaPK calls Strang split source with `0.5*dt`".

## Impact
A source following the documentation is applied twice as strong as intended.

## Evidence
Test source (not part of the patch) that adds `dt` to the total energy density in every call, i.e., heating with a rate of 1, enrolled for `inputs/sod.in` with periodic boundaries (volume 1): the total energy increases by 0.2000 until t = 0.1, i.e., with a rate of 2.0. Without the source, it does not change.

## Fix
Pass `0.5 * tm.dt`. **To decide:** existing downstream code may already compensate by halving dt itself, so this needs a changelog entry. The alternative is to fix the documentation instead. The signatures in docs/user_pgen.md are outdated as well (the `SimTime` argument is missing).
