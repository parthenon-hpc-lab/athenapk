import sys, h5py, numpy as np
def load(f):
    h=h5py.File(f,'r'); g=h['tracers/SwarmVars']; return h,{k.replace('swarm.',''):np.ravel(g[k][:]) for k in g}
t=sys.argv[1]
h,b=load(f'parthenon.{t}u.final.rhdf')
c=h['cons'][:]; v=(c[:,1]/c[:,0]).reshape(-1); xc=(np.arange(v.size)+.5)/v.size
dv=np.gradient(v,xc); i=np.clip((b['x']*v.size).astype(int),1,v.size-2)
print('div_v on tracers vs dvx/dx of host cell: max|diff|',np.abs(b['div_v']-dv[i]).max(),' max|dvx/dx|',np.abs(dv).max())
print('rot_v range',b['rot_v'].min(),b['rot_v'].max(),' grad_pressure_y: nan',np.isnan(b['grad_pressure_y']).sum(),'of',len(b['x']),'max|.|',np.nanmax(np.abs(b['grad_pressure_y'])))
h,b=load(f'parthenon.{t}s.00000.rhdf'); lv=h['Levels'][:]; n=h['tracers/counts'][:]
print('tracers per block level0',set(n[lv==0]),'level1',set(n[lv==1]))
