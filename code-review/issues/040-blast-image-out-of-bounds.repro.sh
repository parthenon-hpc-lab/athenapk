# run from an empty directory with B=<athenaPK binary> I=<repo>/inputs
python3 - <<P2
import numpy as np
a = np.zeros((16, 16), int); a[:, 8:] = 1
open('img16.pbm', 'wb').write(b'P4\n# c\n16 16\n' + np.packbits(a, axis=1).tobytes())
P2
$B -i $I/blast_image.in parthenon/mesh/refinement=none parthenon/time/nlim=0 \
  parthenon/mesh/nx1=16 parthenon/mesh/nx2=16 parthenon/meshblock/nx1=16 parthenon/meshblock/nx2=16 \
  parthenon/mesh/x2min=-1 parthenon/mesh/x2max=1 problem/blast/radius_outer=1e-6 problem/blast/input_image=$PWD/img16.pbm
python3 -c "
import h5py, glob
d = h5py.File(glob.glob('*.00000.phdf')[0])['prim'][0, 0, 0]
print('bottom', d[0].astype(int)); print('top', d[-1].astype(int))"
