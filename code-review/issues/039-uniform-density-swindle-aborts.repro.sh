T="-i ../../inputs/turbulence.in parthenon/mesh/nx1=16 parthenon/mesh/nx2=16 parthenon/mesh/nx3=16 parthenon/meshblock/nx1=16 parthenon/meshblock/nx2=16 parthenon/meshblock/nx3=16 parthenon/mesh/multigrid=true self_gravity/solver=multigrid self_gravity/multigrid_solver_params/absolute_residual_tolerance=1e-10 self_gravity/multigrid_solver_params/relative_residual_tolerance=1e-6 self_gravity/multigrid_solver_params/max_iterations=200 parthenon/time/nlim=5 parthenon/output2/dt=100 parthenon/output3/dt=100"
r(){ n=$1; shift; timeout 90 $B "$@" > $n.log 2>&1; echo "== $n exit $?" $(grep -E "Final RMS" $n.log | cut -c1-300) "last:" $(grep cycle= $n.log | tail -n1 | cut -c1-60); }
# Run from <tree>/run/<dir>; set B to the athenaPK binary first
for rho in 1.0 0.1 0.3 1.1; do r turb$rho $T problem/turbulence/rho0=$rho; done
J="-i ../../inputs/jeans.in parthenon/output0/dt=100 parthenon/output1/dt=100 parthenon/mesh/nx1=64"
for rho in 0.1 0.3 0.7 1.1 1e-3; do r un$rho $J problem/jeans/amp=0 problem/jeans/rho0=$rho parthenon/time/nlim=3; done
