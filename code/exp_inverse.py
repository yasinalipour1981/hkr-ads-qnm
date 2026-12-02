"""E5 sensitivity kernels (Frechet derivative of w with respect to the potential) and bump tests.
E6 inverse problem: identifiability (Jacobian SVD), degeneracy curve of the three-datum set,
regularised Levenberg-Marquardt reconstruction with noise (Monte Carlo, parallel)."""
import sys
import numpy as np
import scipy.linalg as sla
from joblib import Parallel, delayed
from model import BH
from spectral import ef_matrices, cheb_c, qnms, ef_eigs, _coeffs
from ckpt import cached

import os
N_JOBS = int(os.environ.get("QNM_JOBS", "-1"))   # number of processes for the Monte Carlo runs (-1: all cores)
TRUE = BH(g=.4, l=.1, a=.05, P=.005)
NAMES = ["g", "a", "l", "P"]


# ------------------------------------------------------------------ E5 kernels
def kernel(bh, lam, n=0, N=70):
    """Return r*, r, density k(r*) with dw = int k(r*) dV(r*) dr*, and w."""
    A, B = ef_matrices(bh, lam, N)
    w, vl, vr = sla.eig(A, B, left=True, right=True)
    ref = qnms(bh, lam, N=N, N2=int(1.3 * N), tol=1e-6)[n]
    j = np.argmin(abs(w - ref))
    x, y = vr[:, j], vl[:, j]
    z, D1, D2, W = cheb_c(N)
    rh = bh.rh
    F = _coeffs(bh, z)[1]
    # perturbation dA = -diag(rh^2 U/z), U = dV/f = dV z^2/F  ->  dA_jj = -rh^2 z dV / F
    den = y.conj() @ B @ x
    Kz = np.zeros(N + 1, complex)
    inner = slice(1, N)  # exclude endpoints (z=0: U->0 for bounded dV; z=1: f=0, measure zero)
    Kz[inner] = -(y.conj()[inner] * x[inner]) * rh**2 * z[inner] / F[inner] / den
    # convert discrete weights to a density in r*: dr*/dz = -rh/F
    dens = np.zeros(N + 1, complex)
    dens[inner] = Kz[inner] / W[inner] / (rh / F[inner])
    r = np.where(z > 0, rh / np.where(z > 0, z, 1), np.inf)
    return z, r, dens, w[j], Kz


def bump_shift(bh, lam, w0, center_r, height, width_r=0.5, N=90):
    """Exact (re-solved) shift of the mode nearest w0 for the bump
    dV = height * f(r)/f(c) * exp(-((r-c)/width)^2). The factor f makes dV vanish at the horizon,
    so U = dV/f is smooth and the perturbation is local in r_* (a Gaussian in r with a nonzero
    value at r_h is a long-range perturbation in r_* and gives an ill-posed test)."""
    A, B = ef_matrices(bh, lam, N)
    z, *_ = cheb_c(N)
    rh = bh.rh
    r = rh / np.where(z > 0, z, 1.0)
    U = height * np.exp(-((r - center_r) / width_r) ** 2) / bh.f(np.array([center_r]))[0]
    dA = np.diag(np.where(z > 0, -rh**2 * U / np.where(z > 0, z, 1.0), 0.0))
    w = sla.eig(A + dA, B, right=False)
    return w[np.argmin(abs(w - w0))]


def E5():
    out = {}
    bh = TRUE
    for L in (0, 1, 2):
        lam = L * (L + 1.0)
        z, r, dens, w, Kz = kernel(bh, lam, n=0, N=90)
        zz, *_ = cheb_c(90)
        rr = bh.rh / np.where(zz > 0, zz, 1e-12)
        dV = 1e-6 * bh.f(rr) / bh.f(np.array([4.0]))[0] * np.exp(-((rr - 4.0) / 0.5) ** 2)
        out[f"K_L{L}"] = dict(w=w, r=r[1:-1], dens=dens[1:-1], pred=np.sum(Kz[1:-1] * dV[1:-1]),
                              exact=bump_shift(bh, lam, w, 4.0, 1e-6, N=90) - w)
    ws = qnms(bh, 6.0, N=100, N2=130, tol=1e-6)[:4]
    hs = np.logspace(-6, -1, 11)
    for c in (3.0, 8.0):
        out[f"bump_c{c}"] = dict(w=ws, h=hs, drift=[[abs(bump_shift(bh, 6.0, w0, c, hh, N=220) - w0) for w0 in ws] for hh in hs],
                                 drift_N80=[[abs(bump_shift(bh, 6.0, w0, c, hh, N=280) - w0) for w0 in ws] for hh in hs])
    # dV/dg profile (where the regular core acts), finite difference in g at fixed r
    r = np.linspace(bh.rh, 12, 400)
    V = lambda b, lam: b.f(r) * (lam / r**2 + b.fp(r) / r)
    out["dVdg"] = dict(r=r, L2=(V(bh.with_(g=bh.g + 1e-5), 6.0) - V(bh.with_(g=bh.g - 1e-5), 6.0)) / 2e-5,
                       V2=V(bh, 6.0))
    return out


# ------------------------------------------------------------------ E6 inverse problem
def obs(p, which, N=44, cache={}):
    """Observable vector for parameters p=(g,a,l,P), M=1. Modes tracked from TRUE values."""
    g, a, l, P = p
    bh = BH(g=g, a=a, l=l, P=P)
    d = []
    for item in which:
        if item == "b":
            d.append(bh.b_crit())
        elif item == "sa":   # sin of the shadow angle for a static observer at r_O -> inf: b_c / L_AdS
            d.append(bh.b_crit() / bh.L_ads)
        elif item == "T":
            d.append(bh.T())
        else:            # ('w', L, n)
            _, L, n = item
            key = (L, n)
            if key not in cache:
                cache[key] = qnms(TRUE, L * (L + 1.0), N=60)[n]
            w = ef_eigs(bh, L * (L + 1.0), N)
            w = w[np.argmin(abs(w - cache[key]))]
            d += [w.real, w.imag]
    return np.array(d)


DATASETS = {
    "D1_shadow+w20": ["b", ("w", 2, 0)],
    "D2_shadow+w20+w21": ["b", ("w", 2, 0), ("w", 2, 1)],
    "D3_w00+w10+w20": [("w", 0, 0), ("w", 1, 0), ("w", 2, 0)],
    "D4_D3+shadow+T": [("w", 0, 0), ("w", 1, 0), ("w", 2, 0), "b", "T"],
}
P0 = np.array([TRUE.g, TRUE.a, TRUE.l, TRUE.P])


def jac(p, which, h=1e-5):
    J = []
    for k in range(4):
        e = np.zeros(4); e[k] = h * max(abs(p[k]), 1e-3)
        J.append((obs(p + e, which) - obs(p - e, which)) / (2 * e[k]))
    return np.array(J).T


def lm(dobs, which, p_start, sig, prior=None, alpha=0.0, iters=60):
    """Levenberg-Marquardt on log-parameters with optional Tikhonov term alpha*|log p - log prior|^2."""
    q = np.log(p_start)
    qp = np.log(prior) if prior is not None else q.copy()
    mu = 1e-2
    def cost(q):
        rres = (obs(np.exp(q), which) - dobs) / sig
        return rres, rres @ rres + alpha * np.sum((q - qp) ** 2)
    res, C0 = cost(q)
    for _ in range(iters):
        J = jac(np.exp(q), which) * np.exp(q)[None, :] / sig[:, None]
        Hm = J.T @ J + alpha * np.eye(4)
        gvec = J.T @ res + alpha * (q - qp)
        step = -np.linalg.solve(Hm + mu * np.diag(np.diag(Hm) + 1e-12), gvec)
        qn = q + step
        try:
            rn, Cn = cost(qn)
        except Exception:
            Cn = np.inf
        if Cn < C0:
            q, res, C0 = qn, rn, Cn; mu = max(mu / 3, 1e-9)
            if np.max(abs(step)) < 1e-10:
                break
        else:
            mu *= 4
            if mu > 1e8:
                break
    return np.exp(q), C0


def degeneracy_curve(which, lvals=None):
    """Continuation in l from the true value: solve (g, a, P) so that the D1 data equal the true data."""
    dtrue = obs(P0, which)
    sols = []
    for direction in (np.arange(0.1, 0.5001, 0.025), np.arange(0.095, -0.0001, -0.005)):
        x = P0[[0, 1, 3]].copy()
        for l in direction:
            ok = False
            for _ in range(60):
                p = np.array([x[0], x[1], l, x[2]])
                try:
                    r = obs(p, which) - dtrue
                    J = jac(p, which)[:, [0, 1, 3]]
                except Exception:
                    break
                dx = np.linalg.lstsq(J, -r, rcond=None)[0]
                t = 1.0
                while t > 1e-3:
                    xn = x + t * dx
                    try:
                        if xn[0] > 0 and 0 <= xn[1] < 1 and xn[2] > 0:
                            BH(g=xn[0], a=xn[1], l=l, P=xn[2]).rh
                            break
                    except Exception:
                        pass
                    t /= 2
                x = x + t * dx
                if np.max(abs(t * dx / x)) < 1e-11:
                    ok = True; break
            if not ok:
                break
            p = np.array([x[0], x[1], l, x[2]])
            sols.append(dict(l=float(l), g=x[0], a=x[1], P=x[2],
                             resid=float(np.max(abs(obs(p, which) - dtrue) / abs(dtrue))),
                             w21=complex(*obs(p, [("w", 2, 1)])), w00=complex(*obs(p, [("w", 0, 0)])),
                             T=BH(g=x[0], a=x[1], l=l, P=x[2]).T()))
    sols.sort(key=lambda d: d["l"])
    return sols


def _mc_one(seed, which, noise):
    rng = np.random.default_rng(seed)
    dtrue = obs(P0, which)
    sig = noise * abs(dtrue)
    dobs = dtrue + sig * rng.standard_normal(len(dtrue))
    best = None
    for _ in range(4):  # multi-start; keep the lowest misfit
        start = P0 * np.exp(0.3 * rng.standard_normal(4))
        try:
            p, C = lm(dobs, which, start, sig)
        except Exception:
            continue
        if best is None or C < best[1]:
            best = (p, C)
    return np.append(best[0], best[1] / len(dtrue))


def E6():
    out = {}
    for name, which in DATASETS.items():
        J = jac(P0, which)
        Jrel = J * P0[None, :] / abs(obs(P0, which))[:, None]
        U, S, Vt = np.linalg.svd(Jrel)
        out[name] = dict(sv=S, vt=Vt, rank=int(np.sum(S > 1e-8 * S[0])), cond=float(S[0] / S[-1]) if len(S) >= 4 else np.inf)
    out["degeneracy_D1"] = degeneracy_curve(DATASETS["D1_shadow+w20"])
    mc = {}
    for name in ("D2_shadow+w20+w21", "D3_w00+w10+w20", "D4_D3+shadow+T"):
        for noise in (1e-4, 1e-3, 1e-2):
            ps = Parallel(n_jobs=N_JOBS)(delayed(_mc_one)(s, DATASETS[name], noise) for s in range(120))
            ps = np.array(ps); chi2 = ps[:, 4]; ps = ps[:, :4]
            rel = np.abs(ps / P0 - 1)
            mc[f"{name}|{noise}"] = dict(median_rel=np.median(rel, axis=0), p90_rel=np.quantile(rel, 0.9, axis=0),
                                         samples=ps, chi2=chi2, frac_bad=float(np.mean(np.max(rel, axis=1) > 0.5)))
    out["mc"] = mc
    return out


DATASETS_ANGLE = {
    "S1a_angle+w20": ["sa", ("w", 2, 0)],
    "S2a_angle+w20+w21": ["sa", ("w", 2, 0), ("w", 2, 1)],
    "S3_w00+w10+w20": [("w", 0, 0), ("w", 1, 0), ("w", 2, 0)],
    "S4a_S3+angle+T": [("w", 0, 0), ("w", 1, 0), ("w", 2, 0), "sa", "T"],
}


def E6b():
    """E6 repeated with the observable shadow angle (sin alpha_inf = b_c/L_AdS) in place of b_c."""
    out = {}
    for name, which in DATASETS_ANGLE.items():
        J = jac(P0, which)
        Jrel = J * P0[None, :] / abs(obs(P0, which))[:, None]
        U, S, Vt = np.linalg.svd(Jrel)
        out[name] = dict(sv=S, vt=Vt, rank=int(np.sum(S > 1e-8 * S[0])), cond=float(S[0] / S[-1]) if len(S) >= 4 else np.inf)
    out["degeneracy_S1a"] = degeneracy_curve(DATASETS_ANGLE["S1a_angle+w20"])
    mc = {}
    for name in ("S2a_angle+w20+w21", "S4a_S3+angle+T"):
        for noise in (1e-4, 1e-3, 1e-2):
            ps = Parallel(n_jobs=N_JOBS)(delayed(_mc_one)(s, DATASETS_ANGLE[name], noise) for s in range(120))
            ps = np.array(ps); chi2 = ps[:, 4]; ps = ps[:, :4]
            rel = np.abs(ps / P0 - 1)
            mc[f"{name}|{noise}"] = dict(median_rel=np.median(rel, axis=0), p90_rel=np.quantile(rel, 0.9, axis=0),
                                         samples=ps, chi2=chi2, frac_bad=float(np.mean(np.max(rel, axis=1) > 0.5)))
    out["mc"] = mc
    return out


def degeneracy_curve_g(which, gmax=1.2):
    """Same as degeneracy_curve, but continued in g (the angle curve has a turning point in l)."""
    dtrue = obs(P0, which)
    sols = []
    def newton(g, x):
        for _ in range(60):
            p = np.array([g, x[0], x[1], x[2]])
            r = obs(p, which) - dtrue
            J = jac(p, which)[:, [1, 2, 3]]
            dx = np.linalg.lstsq(J, -r, rcond=None)[0]
            t = 1.0
            while t > 1e-3:
                xn = x + t * dx
                try:
                    if 0 <= xn[0] < 1 and 0 <= xn[1] < 1 and xn[2] > 0:
                        BH(g=g, a=xn[0], l=xn[1], P=xn[2]).rh
                        break
                except Exception:
                    pass
                t /= 2
            x = x + t * dx
            if np.max(abs(t * dx / x)) < 1e-11:
                return x
        return None
    for direction in (np.arange(0.4, 0.0, -0.02), np.arange(0.42, gmax, 0.02)):
        x = P0[[1, 2, 3]].copy()
        for g in direction:
            try:
                xs = newton(g, x)
            except Exception:
                xs = None
            if xs is None:
                break
            x = xs
            p = np.array([g, x[0], x[1], x[2]])
            sols.append(dict(g=float(g), a=x[0], l=x[1], P=x[2],
                             resid=float(np.max(abs(obs(p, which) - dtrue) / abs(dtrue))),
                             w21=complex(*obs(p, [("w", 2, 1)])), w00=complex(*obs(p, [("w", 0, 0)])),
                             T=BH(g=g, a=x[0], l=x[1], P=x[2]).T()))
    sols.sort(key=lambda d: d["g"])
    return sols


def E6c():
    return {"curve": degeneracy_curve_g(DATASETS_ANGLE["S1a_angle+w20"])}


if __name__ == "__main__":
    jobs = {"E5": ("E5_kernels", E5), "E6": ("E6_inverse", E6),
            "E6b": ("E6b_inverse_angle", E6b), "E6c": ("E6c_degeneracy_angle", E6c)}
    for key in (sys.argv[1:] or list(jobs)):
        name, fn = jobs[key]
        r = cached(name, fn)
        print(key, r["_seconds"])
