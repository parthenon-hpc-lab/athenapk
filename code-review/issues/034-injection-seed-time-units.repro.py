import sys
import h5py,numpy as np
def load(f,sw='tracers'):
    h=h5py.File(f,'r'); g=h[sw+'/SwarmVars'] if sw+'/SwarmVars' in h else h[sw]
    d={}
    for k in g: d[k.replace('swarm.','')]=np.ravel(g[k][:])
    return h,d
import numpy as np
for n in sys.argv[1:]:
    h,d=load(f'parthenon.{n}.final.rhdf'); c=np.unique(np.stack([d['x'],d['y']]),axis=1,return_counts=True)[1]
    N=len(d['x']); lam=N/1024
    print(n,'t',h['Info'].attrs['Time'],'injected',N,'distinct cells hit',len(c),'of 1024; Poisson expectation',round(1024*(1-np.exp(-lam))),'max per cell',c.max())
