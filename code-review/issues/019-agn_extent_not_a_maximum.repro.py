import sys,glob,h5py,numpy as np
for f in sorted(glob.glob(sys.argv[1])):
    h=h5py.File(f);u=h['cons'][...]; X=h['VolumeLocations/x'][...];Y=h['VolumeLocations/y'][...];Z=h['VolumeLocations/z'][...]
    r=np.sqrt(X[:,None,None,:]**2+Y[:,None,:,None]**2+Z[:,:,None,None]**2)
    c=u[:,5]/u[:,0]; m=c>0.5; print(f,'cycle',h['Info'].attrs['NCycle'],'true extent',r[m].max() if m.any() else 0,'last cell in loop order',r[m][-1] if m.any() else None)
