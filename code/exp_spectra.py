"""E1 convergence/timing, E2 spectra of Fig. 2, E3 eikonal accuracy versus L and P."""
import time
import numpy as np
from model import BH, reduced
from spectral import ef_eigs, hyp_eigs, qnms
from ckpt import cached

FULL1 = BH(g=.4, l=.1, a=.05, P=.005)
W_SCHW2 = 0.48364387221071 - 0.09675877598687j     # Leaver, l=2 scalar


def nearest(w, ref):
    return w[np.argmin(abs(w - ref))]


def E1():
    out = {}
    cases = {"Full1_L2": (FULL1, 6.0), "SAdS_rp1_L0": (BH(P=3 / (8 * np.pi), M=1.0), 0.0),
             "Schw_L2": (BH(), 6.0)}
    Ns = list(range(8, 121, 4))
    for name, (bh, lam) in cases.items():
        if bh.c > 0:
            ref = nearest(ef_eigs(bh, lam, 80), qnms(bh, lam, N=60)[0])
        else:
            ref = W_SCHW2
        rec = {"ref": ref, "N": Ns, "ef": [], "hyp": []}
        for N in Ns:
            if bh.c > 0:
                rec["ef"].append(float(abs(nearest(ef_eigs(bh, lam, N), ref) - ref) / abs(ref)))
            rec["hyp"].append(float(abs(nearest(hyp_eigs(bh, lam, N), ref) - ref) / abs(ref)))
        # timing at N=60 (median of 20)
        tt = []
        for _ in range(20):
            t0 = time.perf_counter(); (ef_eigs if bh.c > 0 else hyp_eigs)(bh, lam, 60); tt.append(time.perf_counter() - t0)
        rec["t60_ms"] = 1e3 * float(np.median(tt))
        out[name] = rec
    return out


def E2():
    res = []
    for l in (0.05, 0.15, 0.25, 0.4):
        bh = BH(g=.4, a=.05, P=.005, l=l)
        for L in (2, 3, 4):
            w = qnms(bh, L * (L + 1), N=100, N2=130, tol=1e-7, kmax=8)
            for n in range(4):
                res.append(dict(l=l, L=L, n=n, exact=w[n] if n < len(w) else None,
                                paper=bh.eikonal(L, n, "paper"), cardoso=bh.eikonal(L, n, "cardoso")))
    return {"rows": res}


def E3():
    out = {}
    for name, bh in {"Full1": FULL1, "Full1_flat": FULL1.with_(P=0.0)}.items():
        rec = {"L": [], "w0": [], "spec": [], "paper": [], "cardoso": []}
        for L in list(range(2, 13)) + [16, 20, 25, 30]:
            N = 60 + 4 * L
            if bh.c > 0:
                w = qnms(bh, L * (L + 1), N=N, N2=int(1.3 * N), tol=1e-7, kmax=10)
            else:
                w = qnms(bh, L * (L + 1), N=max(N, 90), N2=int(1.25 * max(N, 90)), method="hyp", tol=2e-5, kmax=6)
                w = w[w.real > 0.05]
            rec["L"].append(L); rec["w0"].append(w[0]); rec["spec"].append(list(w[:10]))
            rec["paper"].append(bh.eikonal(L, 0, "paper")); rec["cardoso"].append(bh.eikonal(L, 0, "cardoso"))
        out[name] = rec
    # damping-ordered fundamental versus pressure at L=2 (exact vs eikonal)
    Ps = np.linspace(0.0005, 0.03, 25)
    pr = {"P": Ps, "w0": [], "paper": [], "cardoso": []}
    for P in Ps:
        bh = FULL1.with_(P=float(P))
        w = qnms(bh, 6.0, N=90, N2=120, tol=1e-8)
        pr["w0"].append(w[0]); pr["paper"].append(bh.eikonal(2, 0, "paper")); pr["cardoso"].append(bh.eikonal(2, 0, "cardoso"))
    out["vsP"] = pr
    return out


if __name__ == "__main__":
    for nm, fn in [("E1_convergence", E1), ("E2_spectra", E2), ("E3_eikonal", E3)]:
        r = cached(nm, fn)
        print(nm, "ok", r.get("_seconds"))
