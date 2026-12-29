import sys
import h5py,numpy as np
def load(f,sw='tracers'):
    h=h5py.File(f,'r'); g=h[sw+'/SwarmVars'] if sw+'/SwarmVars' in h else h[sw]
    d={}
    for k in g: d[k.replace('swarm.','')]=np.ravel(g[k][:])
    return h,d
for f in sys.argv[1:]:
    h,d=load(f); lv=h['Levels'][:]; lx=h['Locations/x'][:]; ly=h['Locations/y'][:]
    fi=lv==lv.max(); x0,x1=lx[fi].min(),lx[fi].max(); y0,y1=ly[fi].min(),ly[fi].max()
    print(f,'t',h['Info'].attrs['Time'],'N',len(d['x']),'fine x',x0,x1,'y',y0,y1)
    m=(d['y']>y0+1/16)&(d['y']<y1-1/16)
    e=np.arange(-64,65)/128.
    H,_=np.histogram(d['x'][m]+1e-9,e); exp=20*(y1-y0-1/8)*128
    r=H/exp
    s=int(round((x0+.5)*128)); t=int(round((x1+.5)*128))
    print('  expected per fine column',exp,' poisson rel err',exp**-.5)
    print('  fine cells at upstream c->f face:',r[s:s+6].round(3),' interior mean',r[s+6:t-6].mean().round(3), 'downstream', r[t-4:t].round(3))
    # coarse
    rc=(r[0:s].reshape(-1,2).sum(1)/2).round(3); rd=(r[t:].reshape(-1,2).sum(1)/2).round(3)
    print('  coarse upstream last4',rc[-4:],' coarse downstream first4',rd[:4])
