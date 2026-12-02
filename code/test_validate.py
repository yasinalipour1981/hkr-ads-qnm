import numpy as np, time
from model import BH, reduced
from spectral import qnms, ef_eigs, hyp_eigs
np.set_printoptions(precision=10, linewidth=150)
P1 = 3/(8*np.pi)
for rp, ref in [(1.0, 2.7982-2.6712j), (100.0, 184.95-266.38j), (0.4, None)]:
    bh = BH(P=P1, M=(rp+rp**3)/2)
    t=time.time(); e = qnms(bh, 0, N=60, method='ef'); t1=time.time()-t
    h = qnms(bh, 0, N=60, method='hyp')
    print('SAdS rp=',rp,'rh=',bh.rh,'EF',e[:3],'HYP',h[:3],'ref',ref,'t=%.3fs'%t1)
for L, ref in [(0,0.110455-0.104896j),(1,0.292936-0.097660j),(2,0.483644-0.096759j)]:
    bh = BH()
    h = qnms(bh, L*(L+1), N=60, method='hyp')
    print('Schw L',L,h[:2],'ref',ref, 'err',abs(h[0]-ref))
