# usage: alfven.sh <binary> <workdir>; uniform gas + uniform Bx, one cycle, vA ceiling
I=$SP/trees/cluster_a/inputs
for c in "0.01 1 5" "4 100 10" "2 2.9 2"; do set -- $1 $2 $c
rm -rf $2; mkdir -p $2; (cd $2; $1 -i $I/cluster/cooling.in cooling/enable_cooling=none hydro/{fluid=glmmhd,riemann=hlld} parthenon/output1/dt=1e-12 problem/cluster/uniform_gas/{rho=$3,pres=1} problem/cluster/uniform_b_field/{init_uniform_b_field=true,bx=$4,by=0,bz=0} problem/cluster/clips/{clip_r=5,vAceil=$5} parthenon/time/nlim=1 parthenon/output2/dt=1e-12 >log 2>&1
python3 - $3 $4 $5 <<'P'
import h5py,sys
h=h5py.File('parthenon.prim.final.phdf');p=h['prim'][0,:,4,4,4];r,b,v=map(float,sys.argv[1:])
print('rho0=%g B=%g vA0=%.3f vAceil=%g -> rho after clip %.4g (needed %.4g), vA after clip %.4g'%(r,b,b/r**.5,v,p[0],b*b/v/v,abs(p[5])/p[0]**.5))
P
awk '/time/{for(i=2;i<=NF;i++)if($i~/added_vAceil_mass/)c=i-1} !/^#/{l=$c} END{print "   added_vAceil_mass (volume 8):",l}' *.hst); done
