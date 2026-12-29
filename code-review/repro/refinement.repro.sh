# run from <tree>/run/<dir>; usage: B=<athenaPK> bash rt.sh
# needs refinement.repro.py (prints the block levels) in the same directory
A="-i ../../inputs/sod.in parthenon/mesh/refinement=adaptive parthenon/mesh/numlevel=3 parthenon/meshblock/nx1=32 parthenon/time/nlim=0 parthenon/output0/dt=100"
$B $A parthenon/output0/id=vg1d refinement/type=xyvelocity_gradient refinement/threshold_xyvelocity_gradient=0.01 problem/sod/rho_r=1 problem/sod/pres_r=1 > vg.log 2>&1; echo "xyvelocity_gradient 1D exit $?"; grep -m1 -A2 "Message.*xy" vg.log
$B $A parthenon/output0/id=pg1d refinement/type=pressure_gradient refinement/threshold_pressure_gradient=0.1 > pg.log 2>&1
M="refinement/type=maxdensity refinement/maxdensity_refine_above=0.5 refinement/maxdensity_deref_below=0.3 parthenon/mesh/numlevel=2"
$B $A $M parthenon/output0/id=mdL > mdL.log 2>&1
$B $A $M parthenon/output0/id=mdR problem/sod/rho_l=0.125 problem/sod/pres_l=0.1 problem/sod/rho_r=1 problem/sod/pres_r=1 > mdR.log 2>&1
python3 refinement.repro.py parthenon.pg1d.final.phdf parthenon.mdL.final.phdf parthenon.mdR.final.phdf
