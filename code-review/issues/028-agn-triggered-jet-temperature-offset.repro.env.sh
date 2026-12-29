ulimit -c 0
T=$SP/trees/cluster_b; cd $T/run; X=${X:-$T/bh/bin/athenaPK}
r(){ d=$1; shift; rm -rf $d; mkdir -p $d; (cd $d; timeout 110 $X "$@" > log 2>&1; echo "$d rc=$?"); }
rn(){ n=$1; d=$2; shift 2; rm -rf $d; mkdir -p $d; (cd $d; timeout 110 mpirun --oversubscribe -np $n $X "$@" > log 2>&1; echo "$d rc=$?"); }
M="parthenon/mesh/nx1=32 parthenon/mesh/nx2=32 parthenon/mesh/nx3=32 parthenon/meshblock/nx1=16 parthenon/meshblock/nx2=16 parthenon/meshblock/nx3=16"
NO="parthenon/output2/dt=-1 parthenon/output3/dt=-1"
