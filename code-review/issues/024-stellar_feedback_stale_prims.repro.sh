# usage: stale.sh <binary> <dir>
I=$SP/trees/cluster_a/inputs
rm -rf $2; mkdir -p $2; cd $2
$1 -i $I/cluster/cooling.in cooling/enable_cooling=none parthenon/mesh/nx{1,2,3}=16 parthenon/meshblock/nx{1,2,3}=16 parthenon/time/nlim=1 parthenon/output1/dt=1e-12 parthenon/output2/dt=1e-12 problem/cluster/uniform_gas/{rho=1,pres=1} problem/cluster/init_perturb/{sigma_v=0.5,k_peak_v=2,sol_weight_v=0.0} problem/cluster/stellar_feedback/{stellar_radius=10,exclusion_radius=1e-3,efficiency=1e-20,number_density_threshold=6.014305696670732e+70,temperature_threshold=1e15} >log 2>&1; echo rc=$?
python3 - <<'P'
import h5py
h=h5py.File('parthenon.prim.final.phdf');r=h['prim'][0,0]
print('cycle',h['Info'].attrs['NCycle'],'rho after feedback (threshold 0.3): min',r.min(),'max',r.max())
P
