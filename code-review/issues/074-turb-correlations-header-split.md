# 074: Header of correlations.csv is split over three lines
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/turbulence.cpp:1073
- Affects: Turbulence with tracers and n_lookback
- Changes results: no
- Patch: [074-turb-correlations-header-split.patch](074-turb-correlations-header-split.patch)

## Problem
`outfile << std::endl` is inside the loop over the variable names, so only the first header line starts with '#'.

## Impact
The second and third line start with ', corr_sdot[0]' and ', t_lookback[0]', i.e. they are neither comments nor data, and break e.g. np.loadtxt.

## Evidence
turb_with_tracers.in with n_lookback=40: header takes 3 lines before and a single line after the fix.

## Fix
Move the line break behind the loop. Scripts that skip a fixed number of 3 lines need to be adjusted.
