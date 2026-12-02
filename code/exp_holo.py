"""E4: holographic thermalisation along isobars crossing the small/large (Van der Waals) transition,
and numerical check of the reduction corollaries (critical ratio, s-wave blindness to l)."""
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import cumulative_trapezoid
from model import BH, reduced
from spectral import qnms
from ckpt import cached


def T_of(bh: BH, rh):
    a0, c, g3, s = bh.a0, bh.c, bh.g**3, bh.s
    return s * (a0 * (rh**3 - 2 * g3) + 3 * c * rh**5) / (4 * np.pi * rh * (rh**3 + g3))


def M_of(bh: BH, rh):
    return (rh**3 + bh.g**3) * (bh.a0 + bh.c * rh**2) / (2 * rh**2)


def _crit_funcs():
    import sympy as sp
    r, g = sp.symbols('r g', positive=True)
    A = (r**3 - 2 * g**3) / (r * (r**3 + g**3)); B = r**4 / (r**3 + g**3)
    A1, B1 = sp.diff(A, r), sp.diff(B, r)
    W = sp.simplify(sp.diff(A, r, 2) * B1 - A1 * sp.diff(B, r, 2))
    return sp.lambdify((r, g), W), sp.lambdify((r, g), -A1 / (3 * B1))
_W, _CC = _crit_funcs()


def critical(bh: BH):
    """Critical point at fixed (g, a, l). T = s/(4pi) [a0 A(r) + 3 c B(r)]; dT/dr=0 is linear in c,
    and d2T/dr2=0 then gives W(r,g)=A''B'-A'B''=0, independent of a0 and l (reduction corollary)."""
    g = bh.g
    rr = np.linspace(1.01 * 2**(1/3) * g, 30 * g, 20000)
    v = _W(rr, g)
    k = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    rc = brentq(lambda x: _W(x, g), rr[k[0]], rr[k[0] + 1], xtol=1e-15)
    cc = bh.a0 * _CC(rc, g)
    Pc = 3 * cc / (8 * np.pi)
    Tc = T_of(bh.with_(P=Pc), rc)
    return dict(Pc=Pc, rc=rc, Tc=Tc, rho=Pc * 2 * rc / Tc)


def isobar(bh: BH, rgrid):
    """T, M, first-law-consistent S (dS = dM/T at fixed P,g,a), Gibbs G=M-TS on r_h grid (T>0 part)."""
    T = T_of(bh, rgrid); M = M_of(bh, rgrid)
    dM = np.gradient(M, rgrid)
    S = cumulative_trapezoid(dM / T, rgrid, initial=0.0)
    return T, M, S, M - T * S


def coexistence(T, G):
    """Swallowtail crossing: find T* where the small (first) and large (last) monotone branches have equal G."""
    dT = np.diff(T)
    turn = np.where(np.sign(dT[:-1]) != np.sign(dT[1:]))[0] + 1
    if len(turn) < 2:
        return None
    i1, i2 = turn[0], turn[1]
    Ts, Gs = T[:i1 + 1], G[:i1 + 1]
    Tl, Gl = T[i2:], G[i2:]
    f = lambda t: np.interp(t, Ts, Gs) - np.interp(t, Tl, Gl)
    lo, hi = max(Ts.min(), Tl.min()), min(Ts.max(), Tl.max())
    tt = np.linspace(lo, hi, 2000)
    v = f(tt)
    k = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    return float(brentq(f, tt[k[0]], tt[k[0] + 1])) if len(k) else None


def E4():
    out = {}
    # (i) critical ratio factorisation and its l, a independence pattern
    crit = []
    for g in (0.3, 0.4, 0.6):
        for a in (0.0, 0.05, 0.15):
            for l in (0.0, 0.1, 0.3):
                c = critical(BH(g=g, a=a, l=l))
                crit.append(dict(g=g, a=a, l=l, **c))
    out["critical"] = crit
    # (ii) isobars at (g, a, P) = (0.6, 0.05, 0.006) for several l
    base = BH(g=0.6, a=0.05, P=0.006)
    cr = critical(base)
    out["crit_base"] = cr
    rg = np.linspace(1.0, 7.0, 360)
    iso = {}
    for l in (0.0, 0.1, 0.3):
        b = base.with_(l=l)
        T, M, S, G = isobar(b, rg)
        keep = T > 0
        Tst = coexistence(T[keep], G[keep])
        rec = dict(rh=rg[keep], T=T[keep], M=M[keep], S=S[keep], G=G[keep], Tstar=Tst, w0={}, w0_L2={})
        w0, w2 = [], []
        for rh, Mv in zip(rg[keep], M[keep]):
            bb = b.with_(M=float(Mv))
            w0.append(qnms(bb, 0.0, N=50, N2=64, tol=1e-8)[0])
            w2.append(qnms(bb, 6.0, N=50, N2=64, tol=1e-8)[0])
        rec["w0"], rec["w0_L2"] = w0, w2
        iso[str(l)] = rec
    out["isobar"] = iso
    return out


if __name__ == "__main__":
    r = cached("E4_holo", E4)
    print("E4 ok", r["_seconds"])
    for c in r["critical"]:
        print("g=%.1f a=%.2f l=%.1f Pc=%.6f rc=%.5f Tc=%.6f rho=%.5f rho/(1-l)=%.5f" % (c['g'], c['a'], c['l'], c['Pc'], c['rc'], c['Tc'], c['rho'], c['rho'] / (1 - c['l'])))
    print("base crit", r["crit_base"])
    for l, rec in r["isobar"].items():
        print("l", l, "T* =", rec["Tstar"], "npts", len(rec["T"]))
