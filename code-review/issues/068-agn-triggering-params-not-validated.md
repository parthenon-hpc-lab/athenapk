# 068: Missing AGN triggering parameters lead to divisions by zero instead of an input error
- Severity: Low
- Status: Confirmed (run)
- Location: src/pgen/cluster/agn_triggering.cpp:56-68
- Affects: AGN triggering with incomplete input
- Changes results: no
- Patch: [068-agn-triggering-params-not-validated.patch](068-agn-triggering-params-not-validated.patch)

## Problem
accretion_radius, cold_t_acc and bondi_n0 all default to 0 and are not checked. cold_t_acc is used as divisor for the rate, the removed density and the time step; bondi_n0 as divisor for the Booth-Schaye boost.

## Impact
COLD_GAS without cold_t_acc aborts with 'Got negative density. Consider enabling first-order flux correction...'. accretion_radius=0 silently disables accretion. BOOTH_SCHAYE without bondi_n0 gives an infinite accretion rate for bondi_beta > 0 (code trace).

## Evidence
agn_triggering.in with cold_t_acc=0: negative density error before, 'COLD_GAS triggering requires a positive cold_t_acc.' after the fix. The cluster_agn_triggering suite passes.

## Fix
Require positive values for the parameters used by the selected mode.
