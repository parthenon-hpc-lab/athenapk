# usage: B=<athenaPK> TAG=<prefix> bash refl.sh; run from <tree>/run/<dir>
for o in 2 3; do $B -i ../../inputs/lw_implode.in parthenon/mesh/nx1=64 parthenon/mesh/nx2=64 parthenon/meshblock/nx1=32 parthenon/meshblock/nx2=32 parthenon/time/tlim=1 parthenon/output0/file_type=rst parthenon/output0/dt=10 parthenon/output0/id=$TAG$o tracers/enabled=true tracers/initial_seed_method=random_per_block tracers/tracers_initial_num_tracers_per_cell=10 tracers/advection_method=ito tracers/ito_order=$o > $TAG$o.log 2>&1 & done; wait
python3 - $TAG <<'P'
import h5py,sys,numpy as np
for o in '23':
    for d in ('00000','final'):
        h=h5py.File(f'parthenon.{sys.argv[1]}{o}.{d}.rhdf','r'); x=np.ravel(h['tracers/SwarmVars/swarm.x'][:]); c=h['cons'][:,0]
        print('ito_order',o,d,'t',h['Info'].attrs['Time'],'tracers',len(x),'gas mass',c.sum()/c.size)
P
