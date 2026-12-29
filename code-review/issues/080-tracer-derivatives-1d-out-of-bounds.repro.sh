# usage: B=<athenaPK> TAG=<prefix> bash oned.sh; run from <tree>/run/<dir>
K="-i ../../inputs/sod.in parthenon/output0/file_type=rst parthenon/output0/dt=100 parthenon/time/tlim=0.1 parthenon/meshblock/nx1=32 tracers/enabled=true tracers/initial_seed_method=random_per_block tracers/tracers_initial_num_tracers_per_cell=10 tracers/tracers_fields=div_v,rot_v,grad_pressure_x,grad_pressure_y"
R="parthenon/mesh/refinement=static parthenon/static_refinement0/level=1 parthenon/static_refinement0/x1min=0.5 parthenon/static_refinement0/x1max=0.9 parthenon/static_refinement0/x2min=-0.5 parthenon/static_refinement0/x2max=0.5 parthenon/static_refinement0/x3min=-0.5 parthenon/static_refinement0/x3max=0.5 tracers/tracers_reference_level=0"
$B $K parthenon/output0/id=${TAG}u > ${TAG}u.log 2>&1
$B $K $R parthenon/output0/id=${TAG}s > ${TAG}s.log 2>&1
python3 tracer-derivatives-1d-out-of-bounds.repro.py ${TAG}  # needs that file in the same directory
