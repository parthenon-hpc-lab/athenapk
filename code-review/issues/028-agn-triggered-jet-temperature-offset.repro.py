import h5py,numpy as np,sys,glob
kB=1.3806488e-16; mu=1/(.25*.75+.75*2); mh=1.007947*1.660538921e-24; V=(3.085677580962325e24/3.15576e16)**2
for d in sys.argv[1:]:
    a=h5py.File(glob.glob(d+'/*.00000.phdf')[0])['cons'][:]; b=h5py.File(glob.glob(d+'/*.final.phdf')[0])['cons'][:]
    D=b-a; m=D[:,0]>1e-9*a[:,0]; dr=D[:,0][m]; dm=np.sqrt(sum(D[:,i][m]**2 for i in (1,2,3))); dE=D[:,4][m]
    e=(dE/dr-.5*(dm/dr)**2)
    print(d,m.sum(),'v_jet=%.5f'%np.median(dm/dr),'T of injected gas = %.4e K (requested 1e7)'%(np.median(e)*(2/3)*mu*mh/kB*V))
