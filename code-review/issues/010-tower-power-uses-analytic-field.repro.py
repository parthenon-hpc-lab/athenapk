import numpy as np,sys
P=0.0016599828166743962
for d in sys.argv[1:]:
    h=np.genfromtxt(d+'/parthenon.out1.hst'); hd=[l for l in open(d+'/parthenon.out1.hst') if 'time' in l][0]
    n=[s.split('[')[0].strip() for s in hd.split(']=')[1:]]; t=h[:,0]; ME=h[:,n.index('ME')]; E=h[:,n.index('tot-E')]
    print(d,'ncyc',int(h[-1,2]),'t=%.3e dE/(P t)=%.4f dME/(P t)=%.4f dME/dE=%.4f'%(t[-1],(E[-1]-E[0])/(P*t[-1]),(ME[-1]-ME[0])/(P*t[-1]),(ME[-1]-ME[0])/(E[-1]-E[0])), 'relDivB',h[-1,n.index('relDivB')])
