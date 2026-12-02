"""Table 3 of the article: converged L=2 QNMs for eight configurations, compared with the eikonal formulas."""
import os
import numpy as np, json
from ckpt import ROOT
from model import BH, reduced
from spectral import qnms
rows = [("Schwarzschild",dict()),("KR-Schw",dict(l=.1)),("Hayward",dict(g=.4)),("Hay-KR",dict(g=.4,l=.1)),
        ("Hay-KR-CoS",dict(g=.4,l=.1,a=.05)),("Full1",dict(g=.4,l=.1,a=.05,P=.005)),
        ("Full2",dict(g=.4,l=.2,a=.10,P=.010)),("Full3",dict(g=.4,l=.3,a=.15,P=.020))]
out={}
def Q(b,lam):
    if b.c>0:
        w=qnms(b,lam,N=90,N2=120,method='ef',tol=1e-8)
        return w if len(w)>=3 else qnms(b,lam,N=60,N2=80,method='ef',tol=1e-6)
    w=qnms(b,lam,N=80,N2=100,method='hyp',tol=2e-5); return w[w.real>0.05]
for name,kw in rows:
    bh=BH(**kw); L=2
    ex=Q(bh,6); ex=ex[abs(ex)>1e-8]
    bt,lam,K=reduced(bh,L); exr=K*Q(bt,lam); exr=exr[abs(exr)>1e-8]
    ep=[bh.eikonal(L,n,'paper') for n in (0,1)]; ec=[bh.eikonal(L,n,'cardoso') for n in (0,1)]
    print(f"{name:13s} rh={bh.rh:.4f} exact n0={ex[0]:.6f} n1={ex[1]:.6f} | reduced n0 diff={abs(exr[0]-ex[0]):.1e} | paper {ep[0]:.3f} {ep[1].imag:.3f} | cardoso {ec[0]:.4f} | 4 more: {np.round(ex[2:5],3)}")
    out[name]=dict(params=kw,rh=bh.rh,exact=[[w.real,w.imag] for w in ex[:6]],paper=[[w.real,w.imag] for w in ep],cardoso=[[w.real,w.imag] for w in ec])
json.dump(out,open(os.path.join(ROOT,'table3_spectra.json'),'w'),indent=1)
