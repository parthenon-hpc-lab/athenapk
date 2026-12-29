# 069: The example cluster.in sets non-existing jet parameters, so its jet does not precess
- Severity: Low
- Status: Confirmed (run)
- Location: inputs/cluster/cluster.in:163-164 (parameters read in src/pgen/cluster/jet_coords.hpp:108-110)
- Affects: Users starting from inputs/cluster/cluster.in
- Changes results: yes for that input file (jet tilted and precessing instead of along z)
- Patch: [069-cluster-in-jet-precession-ignored.patch](069-cluster-in-jet-precession-ignored.patch)

## Problem
The file uses `jet_phi` and `jet_theta_dot`, but the code reads `jet_theta`, `jet_phi_dot` and `jet_phi0`. The docs and my_cluster.input use the right names with the same values.

## Impact
The jet is launched along z with a fixed axis. Parthenon only lists the names among the unused parameters.

## Evidence
Startup warning of cluster.in (nlim=0): 'The following input parameters are set but unused: ... problem/cluster/precessing_jet/jet_phi, problem/cluster/precessing_jet/jet_theta_dot'.

## Fix
Rename to jet_theta and jet_phi_dot. That the original intent was a 0.15 rad tilt is inferred from the docs.
