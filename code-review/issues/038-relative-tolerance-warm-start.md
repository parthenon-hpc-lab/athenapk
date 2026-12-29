# 038: The relative Poisson tolerance is measured against the warm-started residual, so solves after the first must reach an unattainable tolerance and the run aborts

- Severity: Medium
- Status: Confirmed (run)
- Location: src/self_gravity/self_gravity_driver.cpp:104 (`SolvePoisson`), src/self_gravity/self_gravity.cpp:319-329 (solver construction)
- Affects: self-gravity runs where `absolute_residual_tolerance` does not catch the solve: relative tolerance only, or code units with large 4 pi G rho (or large 1/dx^2)
- Changes results: yes, within the solver tolerance (looser stopping for warm-started solves)
- Patch: none (see Fix)

## Problem
    const Real initial = solver.GetInitialResidual();
    const Real tolerance = std::max(abs_tol, rel_tol * initial);

The solver keeps the previous potential as initial guess (`initial_guess_is_zero` is false), so
`initial` is only a fraction of the source for every solve but the first. If one solve converged to
`rel_tol * r0`, the next one starts near that residual and has to reduce it by `rel_tol` *again*. After
one or two solves the target lies below the round-off floor of the operator (~eps * phi / dx^2), the
iteration stagnates, and AthenaPK aborts with "failed to converge". docs/self_gravity.md describes
the tolerance as "a fraction of the initial RMS residual"; the consequence for warm starts is not
mentioned. This only works in the shipped decks because `absolute_residual_tolerance = 1e-10`
rescues it for 4 pi G rho ~ 1.

## Impact
- `inputs/jeans.in` with only a relative tolerance of 1e-6 stops in cycle 0.
- `inputs/jeans.in` with its own tolerances (abs 1e-10, rel 1e-8), but a background density of 1e4 or
  1e6 in code units, stops in cycle 0, in the second solve.
- Even if a run survives, it iterates to a much tighter residual than requested.

## Evidence
HEAD, jeans.in with `parthenon/mesh/nx1=64`:

    absolute_residual_tolerance=0 relative_residual_tolerance=1e-6:
      failed to converge after 100 iterations. Final RMS residual = 4.28166e-15,
      required residual < 9.0261e-16 (initial RMS residual = 9.0261e-10)

    problem/jeans/amp=0.01, rho0=1e2: ok; rho0=1e4: exit 134; rho0=1e6: exit 134
    print_per_step output for rho0=1e4:
      solve 1: starts at 7.07e+01, target 7.07e-07, reaches 2.65e-08
      solve 2: starts at 1.53e-02, target 1.53e-10  -> stagnates, abort

(1.5e-10 / 7.07e+01 = 2e-12 relative to the source, although 1e-8 was requested.)

## Fix
No patch, as this changes the documented meaning of a parameter. Recommended: measure the relative
tolerance against the RMS of the source, which is identical for a cold start and independent of the
quality of the guess. `solver_params.absolute_residual_tolerance` is a `std::shared_ptr<Real>` shared
with the solver and `rhs_norm_squared` is already reduced before the solve, so `SolvePoisson` can set

    *abs_tol_ptr = std::max(abs_tol, rel_tol * std::sqrt(rhs_norm_squared / pmesh->GetTotalCells()));

before executing the solver tasks and test against the same value afterwards. The maintainer must decide
whether the looser stopping is acceptable for existing decks. With collapse_be's `rel = 1e-6` it may be
worth tightening the deck value. Alternatively, document that an absolute tolerance above the round-off
floor in code units is mandatory.
