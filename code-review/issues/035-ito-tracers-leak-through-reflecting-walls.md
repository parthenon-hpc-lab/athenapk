# 035: Ito tracers are lost through reflecting walls because the random kick can cross them

- Severity: Medium
- Status: Confirmed (run)
- Location: src/particles/tracers/tracers.cpp:1187-1189 (`AdvectTracers`)
- Affects: `advection_method = ito` with `reflecting` mesh boundaries
- Changes results: yes, for this combination only
- Patch: [035-ito-tracers-leak-through-reflecting-walls.patch](035-ito-tracers-leak-through-reflecting-walls.patch)

## Problem
    x(n) += step[0];

`step` includes a random displacement. No gas crosses a reflecting wall, but a tracer near it can be kicked
outside, where the swarm boundary condition removes it: Parthenon only knows periodic and outflow for swarms, and
AthenaPK's own `reflecting` maps to outflow. docs/input.md mentions that the reflecting boundary is
"without support for particles", but nothing is reported at runtime. The other two methods are not affected in
practice (the normal velocity and the mass flux vanish at the wall).

## Impact
The number of tracers in a closed box decreases steadily, primarily next to the walls.

## Evidence
lw_implode.in (4 reflecting walls), 64^2 cells, 10 tracers per cell, t = 1 (985 cycles), script
035-ito-tracers-leak-through-reflecting-walls.repro.sh. The gas mass is conserved to round-off in all runs.

    HEAD   ito_order=2  40960 -> 39186 tracers (-4.3%)
           ito_order=3  40960 -> 39702 tracers (-3.1%)
           montecarlo, vinterp: 40960 -> 40960
    patch  ito_order=2, 3:      40960 -> 40960

## Fix
Mirror the position at reflecting walls of the domain, the standard treatment for a random walk with a zero
flux boundary. If the combination is not meant to be supported, it should fail at startup instead.
