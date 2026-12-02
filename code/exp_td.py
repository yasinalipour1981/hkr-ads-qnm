"""E7: time-domain profiles and convergence of extracted frequencies (characteristic scheme)."""
import numpy as np
from model import BH
from timedomain import evolve, matrix_pencil
from spectral import qnms
from ckpt import cached
B = BH(g=.4, l=.1, a=.05, P=.005)

def E7():
    out = {}
    for L in (0, 2):
        lam = L * (L + 1.0)
        ex = qnms(B, lam, N=80, N2=104, tol=1e-6)[:3]
        rec = {"spectral": ex, "h": [], "w": [], "err0": [], "err1": []}
        for h in (0.1, 0.05, 0.025, 0.0125):
            t, psi = evolve(B, lam, h=h, T=120, rstar_obs=-1.0, vc=-15, rstar_min=-160)
            st = max(1, int(round(0.1 / h)))
            m = (t > 20) & (t < 70)
            w = matrix_pencil(t[m][::st], psi[m][::st], p=6); w = w[w.real > 0]
            rec["h"].append(h); rec["w"].append(w[:2])
            rec["err0"].append(abs(w[0] - ex[0])); rec["err1"].append(min(abs(w - ex[1])))
            if h == 0.025:
                rec["t"], rec["psi"] = t[::4], psi[::4]
        out[f"L{L}"] = rec
    return out

if __name__ == "__main__":
    r = cached("E7_timedomain", E7)
    print(r["_seconds"]); [print(k, r[k]["h"], ["%.1e" % e for e in r[k]["err0"]], ["%.1e" % e for e in r[k]["err1"]]) for k in ("L0", "L2")]
