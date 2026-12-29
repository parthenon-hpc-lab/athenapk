import h5py,sys,numpy as np,glob
for f in sys.argv[1:]:
    h=h5py.File(f); l=h['Levels'][:]; x=h['Locations/x'][:]
    o=np.argsort(x[:,0]); print(f,len(l),'levels L->R',l[o])
