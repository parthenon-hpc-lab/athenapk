import h5py,numpy as np,sys
f=h5py.File(sys.argv[1]); a=f['acc'][:].astype(float); x=f['Locations/x'][:]; y=f['Locations/y'][:]; z=f['Locations/z'][:]
lev=f['Blocks/loc.level-gid-lid-cnghost-gflag'][:,0]; print(a.shape,x.shape,np.unique(lev,return_counts=True))
c=lambda q:.5*(q[:,1:]+q[:,:-1])
x,y,z=c(x),c(y),c(z)
# fit root-level blocks with the known modes, evaluate residual on every level
inp=dict(l.split('=') for l in open(sys.argv[2]).read().replace(' ','').replace('\t','').split('\n') if l.startswith('k_') and '=' in l)
n=int(sys.argv[3]); K=np.array([[int(float(inp[f'k_{m+1}_{d}'].split('#')[0].strip())) for d in range(3)] for m in range(n)])
def design(b):
    Z,Y,X=np.meshgrid(z[b],y[b],x[b],indexing='ij')
    cols=[np.ones(X.size)]
    for k in K:
        p=2*np.pi*(k[0]*X+k[1]*Y+k[2]*Z).ravel(); cols+=[np.cos(p),np.sin(p)]
    return np.array(cols).T
l0=lev.min(); bl=np.where(lev==l0)[0]
A=np.concatenate([design(b) for b in bl[::4]]); 
for comp in range(3):
    s=np.linalg.lstsq(A,np.concatenate([a[b,comp].ravel() for b in bl[::4]]),rcond=None)[0]
    for l in np.unique(lev):
        bb=np.where(lev==l)[0]
        r=np.concatenate([a[b,comp].ravel()-design(b)@s for b in bb]); v=np.concatenate([a[b,comp].ravel() for b in bb])
        print(f'comp {comp} level {l}: rms residual/rms(acc) = {np.sqrt((r**2).mean()/(v**2).mean()):.3e}')
