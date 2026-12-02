import numpy as np, time
from model import BH
from timedomain import evolve, matrix_pencil
from spectral import qnms
for bh,lam in [(BH(g=.4,l=.1,a=.05,P=.005),6.0),(BH(g=.4,l=.1,a=.05,P=.005),0.0)]:
    ex=qnms(bh,lam,N=80)[:3]
    for h in (0.1,0.05,0.025):
        t0=time.time(); t,psi=evolve(bh,lam,h=h,T=120,rstar_obs=-1.0,vc=-15,rstar_min=-160); dt=time.time()-t0
        m=(t>25)&(t<100); 
        w=matrix_pencil(t[m][::max(1,int(0.1/h))],psi[m][::max(1,int(0.1/h))],p=6)
        w=w[(w.real>0)]
        print(f"lam={lam} h={h} time={dt:.2f}s TD={np.round(w[:2],6)} spectral={np.round(ex[:2],6)} err0={abs(w[0]-ex[0]):.2e}")
