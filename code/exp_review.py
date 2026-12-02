"""Checks added in response to an internal pre-submission review.
R1  distance of every converged L=2 mode from the photon-sphere (eikonal) estimates, configs A-C
R2  parameter derivatives of a QNM: naive potential kernel vs generalized pencil formula vs central differences
R3  damping of the long-lived trapped modes in extended precision (mpmath), double-precision floor
R4  coexistence temperature and s-wave relaxation jump with the Bekenstein-Hawking entropy convention
"""
import os
import sys
import numpy as np
import scipy.linalg as sla
from joblib import Parallel, delayed
from model import BH
from spectral import qnms, ef_matrices, ef_eigs
from ckpt import cached, ROOT

CONF = {"A": BH(g=.4, a=.05, l=.10, P=.005), "B": BH(g=.4, a=.10, l=.20, P=.010), "C": BH(g=.4, a=.15, l=.30, P=.020)}


def R1():
    out = {}
    for k, bh in CONF.items():
        w = qnms(bh, 6.0, N=100, N2=130, tol=1e-8, kmax=12)
        rec = dict(modes=w)
        for form in ("paper", "cardoso"):
            e = bh.eikonal(2, 0, form)
            d = abs(w - e) / abs(e)
            rec[form] = dict(eik=e, nearest=w[np.argmin(d)], reldist=float(d.min()))
        out[k] = rec
    return out


def _track(bh, lam, w0, N):
    w = ef_eigs(bh, lam, N)
    return w[np.argmin(abs(w - w0))]


def R2():
    from exp_inverse import kernel
    bh, lam, N = CONF["A"], 6.0, 60
    A0, B0 = ef_matrices(bh, lam, N)
    w, vl, vr = sla.eig(A0, B0, left=True, right=True)
    j = np.argmin(abs(w - (0.9046358214 - 0.0922648768j)))
    w0, x, y = w[j], vr[:, j], vl[:, j]
    den = y.conj() @ B0 @ x
    _, r, _, wk, Kz = kernel(bh, lam, n=0, N=N)
    rin = r[1:-1]
    out = {"w0": w0}
    for p in ("g", "a", "l", "P"):
        v = getattr(bh, p); h = 1e-6 * v
        bp, bm = bh.with_(**{p: v + h}), bh.with_(**{p: v - h})
        cd = (_track(bp, lam, w0, N) - _track(bm, lam, w0, N)) / (2 * h)
        Ap, Bp = ef_matrices(bp, lam, N); Am, Bm = ef_matrices(bm, lam, N)
        gen = y.conj() @ ((Ap - Am) - w0 * (Bp - Bm)) @ x / (2 * h) / den
        V = lambda b: b.f(rin) * (lam / rin**2 + b.fp(rin) / rin)
        naive = np.sum(Kz[1:-1] * (V(bp) - V(bm)) / (2 * h))
        out[p] = dict(cd=cd, general=gen, naive=naive,
                      err_general=float(abs(gen - cd) / abs(cd)), err_naive=float(abs(naive - cd) / abs(cd)))
    return out


# ------------------------------------------------------------------ R3: extended precision
def mp_mode(bhp, L, N, w_guess, dps=50, maxit=40):
    import mpmath as mp
    mp.mp.dps = dps
    g, a, l, P, M = (mp.mpf(str(t)) for t in bhp)
    s, a0, c, g3 = 1 / (1 - l), 1 - a, 8 * mp.pi * P / 3, g**3
    poly = lambda r: c * r**5 + a0 * r**3 + (c * g3 - 2 * M) * r**2 + a0 * g3
    rh = mp.findroot(poly, mp.mpf(str(BH(*bhp).rh)))
    lam = mp.mpf(L * (L + 1))
    n1 = N + 1
    x = [mp.cos(mp.pi * k / N) for k in range(n1)]
    z = [(1 - xi) / 2 for xi in x]
    cc = [(2 if k in (0, N) else 1) * (-1) ** k for k in range(n1)]
    D1 = mp.zeros(n1, n1)
    for i in range(n1):
        for k in range(n1):
            if i != k:
                D1[i, k] = -2 * mp.mpf(cc[i]) / cc[k] / (x[i] - x[k])
        D1[i, i] = -sum(D1[i, k] for k in range(n1) if k != i)
    D2 = D1 * D1
    A = mp.zeros(n1, n1); B = mp.zeros(n1, n1)
    for i in range(n1):
        zi = z[i]
        D = rh**3 + g3 * zi**3
        F = s * (a0 * zi**2 - 2 * M * rh**2 * zi**3 / D + c * rh**2)
        G = s * (-2 * M * rh**2 * zi**3 * (2 * g3 * zi**3 - rh**3) / D**2 + 2 * c * rh**2)
        E0 = s * zi * (6 * a0 - 12 * M * rh**2 * zi / D + 6 * M * rh**2 * zi * (2 * g3 * zi**3 - rh**3) / D**2)
        for k in range(n1):
            A[i, k] = zi * F * D2[i, k] + (6 * F - G) * D1[i, k]
            B[i, k] = -2j * rh * zi * D1[i, k]
        A[i, i] += E0 - lam * zi
        B[i, i] += -4j * rh
    sig = mp.mpc(w_guess.real, w_guess.imag)
    v = mp.matrix([mp.mpc(1)] * n1)
    hist = []
    for _ in range(maxit):
        yv = mp.lu_solve(A - sig * B, B * v)
        num = sum(mp.conj(yv[k]) * v[k] for k in range(n1)); dn = sum(mp.conj(yv[k]) * yv[k] for k in range(n1))
        wn = sig + num / dn
        nrm = mp.sqrt(dn)
        v = yv / nrm
        hist.append(complex(wn))
        if abs(wn - sig) < mp.mpf(10) ** (-(dps - 12)):
            sig = wn; break
        sig = wn
    return dict(L=L, N=N, re=mp.nstr(sig.real, 25), im=mp.nstr(sig.imag, 12), it=len(hist))


def R3():
    import json
    from ckpt import C
    e3 = json.load(open(os.path.join(ROOT, "E3_eikonal.json")))["Full1"]
    wdict = dict(zip(e3["L"], C(e3["w0"])))
    bhp = (.4, .05, .1, .005, 1.0)
    jobs = []
    for L in (12, 16, 20, 25, 30):
        for N in (60 + 4 * L, 84 + 4 * L):
            jobs.append((L, N, wdict[L]))
    res = Parallel(n_jobs=int(os.environ.get("QNM_JOBS", "-1")))(delayed(mp_mode)(bhp, L, N, w) for L, N, w in jobs)
    dbl = {L: wdict[L] for L in (12, 16, 20, 25, 30)}
    return dict(mp=res, double=dbl)


# ------------------------------------------------------------------ R4: entropy convention
def R4():
    """T* and the s-wave jump in the first-law convention; for comparison, the Bekenstein-Hawking
    choice S = pi r_h^2, and the convention-free band of Gamma_0 over the metastable window
    T_min < T < T_max bounded by the spinodals (turning points of T(r_h))."""
    from exp_holo import T_of, M_of, coexistence
    from scipy.integrate import cumulative_trapezoid
    base = BH(g=0.6, a=0.05, P=0.006)
    rg = np.linspace(1.0, 7.0, 6001)
    gam = lambda b, rr: float(-qnms(b.with_(M=float(M_of(b, rr))), 0.0, N=50, N2=64)[0].imag / T_of(b, rr))
    out = {}
    for l in (0.0, 0.1, 0.3):
        b = base.with_(l=l)
        T, M = T_of(b, rg), M_of(b, rg)
        keep = T > 0
        T, M, r = T[keep], M[keep], rg[keep]
        dT = np.diff(T); turn = np.where(np.sign(dT[:-1]) != np.sign(dT[1:]))[0] + 1
        i1, i2 = turn[0], turn[1]
        Tmax, Tmin = float(T[i1]), float(T[i2])
        rec = dict(Tmin=Tmin, Tmax=Tmax, r_spin=[float(r[i1]), float(r[i2])])
        S1 = cumulative_trapezoid(np.gradient(M, r) / T, r, initial=0.0)
        for conv, S in (("first_law", S1), ("bekenstein", np.pi * r**2)):
            G = M - T * S
            tt = np.linspace(Tmin, Tmax, 200)
            dG = np.interp(tt, T[:i1 + 1], G[:i1 + 1]) - np.interp(tt, T[i2:], G[i2:])
            rec[conv] = dict(Tstar=coexistence(T, G), dG_range=[float(dG.min()), float(dG.max())])
        Ts = rec["first_law"]["Tstar"]
        rs = float(np.interp(Ts, T[:i1 + 1], r[:i1 + 1])); rl = float(np.interp(Ts, T[i2:], r[i2:]))
        rec["first_law"].update(r_small=rs, r_large=rl, Gamma0=[gam(b, rs), gam(b, rl)])
        # band over the metastable window: small branch from T=Tmin to Tmax, large branch from Tmin to Tmax
        rs_lo = float(np.interp(Tmin, T[:i1 + 1], r[:i1 + 1])); rl_hi = float(np.interp(Tmax, T[i2:], r[i2:]))
        rec["band_small"] = [gam(b, rs_lo), gam(b, float(r[i1]))]
        rec["band_large"] = [gam(b, float(r[i2])), gam(b, rl_hi)]
        out[str(l)] = rec
    return out


# ------------------------------------------------------------------ R5: mode ordering along the S1 curve
def _least(b, lam):
    return qnms(b, lam, N=60, N2=80, tol=1e-7, kmax=6)


def R5():
    """Along the S1 (angle) degeneracy curve: least damped L=0 pole (may be purely damped) versus the
    tracked oscillatory branch, and the g where the ordering by damping changes (L=0 n=0, L=2 n=1)."""
    import json
    from exp_inverse import obs, jac, DATASETS_ANGLE, P0
    which = DATASETS_ANGLE["S1a_angle+w20"]
    dtrue = obs(P0, which)
    curve = json.load(open(os.path.join(ROOT, "E6c_degeneracy_angle.json")))["curve"]
    least0 = []
    for x in curve:
        b = BH(g=x["g"], a=x["a"], l=x["l"], P=x["P"])
        least0.append(_least(b, 0.0)[0])
    # fine continuation from g=0.96 to locate the crossings
    x0 = [c for c in curve if abs(c["g"] - 0.96) < 1e-9][0]
    x = np.array([x0["a"], x0["l"], x0["P"]])
    fine = []
    for g in np.arange(0.96, 1.00001, 0.001):
        for _ in range(40):
            p = np.array([g, *x]); r = obs(p, which) - dtrue
            dx = np.linalg.lstsq(jac(p, which)[:, [1, 2, 3]], -r, rcond=None)[0]
            x = x + dx
            if np.max(abs(dx / x)) < 1e-11:
                break
        b = BH(g=g, a=x[0], l=x[1], P=x[2])
        w0, w2 = _least(b, 0.0), _least(b, 6.0)
        pd0 = [w for w in w0 if abs(w.real) < 1e-6]; os0 = [w for w in w0 if abs(w.real) > 1e-3]
        pd2 = [w for w in w2 if abs(w.real) < 1e-6]; os2 = [w for w in w2 if abs(w.real) > 1e-3]
        fine.append(dict(g=float(g), pd0=pd0[0] if pd0 else None, os0=os0[0], pd2=pd2[0] if pd2 else None,
                         os2_n1=os2[1] if len(os2) > 1 else None))
    def cross(key_pd, key_os):
        for a, b in zip(fine[:-1], fine[1:]):
            if a[key_pd] is not None and b[key_pd] is not None and a[key_os] is not None and b[key_os] is not None:
                da = a[key_pd].imag - a[key_os].imag; db = b[key_pd].imag - b[key_os].imag
                if da < 0 <= db:
                    return a["g"] + (b["g"] - a["g"]) * (-da) / (db - da)
        return None
    return dict(least0=least0, g=[c["g"] for c in curve], fine=fine,
                g_cross_L0=cross("pd0", "os0"), g_cross_L2n1=cross("pd2", "os2_n1"))


# ------------------------------------------------------------------ R6: jump at a common temperature
def R6():
    """Gamma_0 of the large branch over the small branch at the same T, for T across the metastable window."""
    from exp_holo import T_of, M_of
    base = BH(g=0.6, a=0.05, P=0.006)
    rg = np.linspace(1.0, 7.0, 6001)
    out = {}
    for l in (0.0, 0.3):
        b = base.with_(l=l)
        T = T_of(b, rg); keep = T > 0; T, r = T[keep], rg[keep]
        dT = np.diff(T); turn = np.where(np.sign(dT[:-1]) != np.sign(dT[1:]))[0] + 1
        i1, i2 = turn[0], turn[1]
        Ts = np.linspace(T[i2], T[i1], 41)
        ratio = []
        for t in Ts:
            rs = float(np.interp(t, T[:i1 + 1], r[:i1 + 1])); rl = float(np.interp(t, T[i2:], r[i2:]))
            gs = -qnms(b.with_(M=float(M_of(b, rs))), 0.0, N=50, N2=64)[0].imag
            gl = -qnms(b.with_(M=float(M_of(b, rl))), 0.0, N=50, N2=64)[0].imag
            ratio.append(gl / gs)
        out[str(l)] = dict(T=Ts, ratio=ratio, min=float(min(ratio)), max=float(max(ratio)))
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["R1", "R2", "R3", "R4", "R5", "R6"]
    for nm in which:
        r = cached({"R1": "R1_eik_nearest", "R2": "R2_param_derivs", "R3": "R3_trapped_mp", "R4": "R4_entropy",
                    "R5": "R5_mode_order", "R6": "R6_common_T"}[nm],
                   globals()[nm])
        print(nm, r["_seconds"])
