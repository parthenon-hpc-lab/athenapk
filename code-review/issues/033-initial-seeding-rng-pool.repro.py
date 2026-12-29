import sys, h5py, numpy as np
r=[]
for f in sys.argv[1:3]:
    h=h5py.File(f,'r'); g=h['tracers/SwarmVars']; c=h['tracers/counts'][:].astype(int); o=np.concatenate([[0],np.cumsum(c)]); lx=h['Locations/x'][:]; ly=h['Locations/y'][:]
    x=np.ravel(g['swarm.x'][:]); y=np.ravel(g['swarm.y'][:])
    r.append([np.stack([x[o[b]:o[b+1]]-lx[b,0],y[o[b]:o[b+1]]-ly[b,0]]) for b in range(len(c))])
n=len(r[0]); print('blocks',n,'tracers/block',r[0][0].shape[1]); print('second file block g vs first file block g+1: max |dx|',max(np.abs(r[1][g]-r[0][g+1]).max() for g in range(n-1)))
print('same block g: smallest max |dx|',min(np.abs(r[1][g]-r[0][g]).max() for g in range(n)))
