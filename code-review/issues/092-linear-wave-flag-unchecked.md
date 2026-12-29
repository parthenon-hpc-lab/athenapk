# 092: Invalid `wave_flag` is silently accepted by the linear wave problem generators
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/linear_wave.cpp:74, src/pgen/linear_wave.cpp:172, src/pgen/linear_wave_mhd.cpp:70, src/pgen/linear_wave_mhd.cpp:166
- Affects: `linear_wave` and `linear_wave_mhd` with a wrong `wave_flag`
- Changes results: no
- Patch: [092-linear-wave-flag-unchecked.patch](092-linear-wave-flag-unchecked.patch)

## Problem
`wave_flag` is used as index of `ev[NWAVE]` and `rem[NWAVE][NWAVE]` without check. In addition, with `test = true`, `tlim` is divided by `ev[wave_flag]`, which is 0 for waves 1 to 3 (hydro) and 3 (MHD) if `vflow = 0`.

## Impact
- `wave_flag = 5` or 6 for hydro (valid for MHD) reads other elements and initializes something that isn't a linear wave.
- For waves with zero speed, `tlim` is infinite and the run only ends at `nlim`.

## Evidence
`-i inputs/linear_wave3d.in`:

- `wave_flag=5`, HEAD: runs without message with `tlim=inf`. Sanitizer: `index 5 out of bounds for type 'double [5]'`
- `wave_flag=3`, HEAD: `tlim=inf`
- patched: both fail with an explicit message

## Fix
Check the range and that the speed is not 0 if `test = true`.
