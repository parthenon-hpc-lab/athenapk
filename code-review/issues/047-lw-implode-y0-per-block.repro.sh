# run from an empty directory with B=<athenaPK binary> I=<repo>/inputs
L="parthenon/mesh/nx1=64 parthenon/mesh/nx2=64 parthenon/output0/dt=-1 parthenon/output0/dn=100 parthenon/output1/dt=-1 parthenon/time/tlim=0.3"
for b in 64 32 16; do mkdir -p lwi$b; (cd lwi$b; $B -i $I/lw_implode.in $L parthenon/meshblock/nx1=$b parthenon/meshblock/nx2=$b > log); done
python3 - <<P2
import h5py,numpy as np
def load(f,var=None):
    h=h5py.File(f,'r'); 
    v=[k for k in ('prim','cons') if k in h][0] if var is None else var
    d=h[v][...]; x=h['Locations/x'][...]; y=h['Locations/y'][...]; z=h['Locations/z'][...]
    xs=np.unique(np.round((x[:,1:]+x[:,:-1])/2,10)); ys=np.unique(np.round((y[:,1:]+y[:,:-1])/2,10)); zs=np.unique(np.round((z[:,1:]+z[:,:-1])/2,10))
    nv=d.shape[1]; out=np.zeros((nv,len(zs),len(ys),len(xs)))
    for b in range(d.shape[0]):
        i=np.searchsorted(xs,round((x[b,0]+x[b,1])/2,10)-1e-9); j=np.searchsorted(ys,round((y[b,0]+y[b,1])/2,10)-1e-9); k=np.searchsorted(zs,round((z[b,0]+z[b,1])/2,10)-1e-9)
        nz,ny,nx=d.shape[2:]; out[:,k:k+nz,j:j+ny,i:i+nx]=d[b]
    return out,xs,ys,zs
import glob
for b in (64, 32, 16):
    for n in ('00000', 'final'):
        r = load(glob.glob('lwi%d/*prim.%s.phdf' % (b, n))[0])[0][0, 0]
        if b == 64: globals()['ref' + n] = r
        ref = globals()['ref' + n]
        print(b, n, 'differing cells', int((abs(r - ref) > 1e-10).sum()), 'asymmetric cells', int((abs(r - r.T) > 1e-10).sum()), 'max diff', abs(r - ref).max())
P2
