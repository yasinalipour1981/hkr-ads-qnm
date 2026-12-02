"""Characteristic (Gundlach-Price-Pullin) time-domain integration of
    psi_{,uv} = -V(r) psi / 4,   u = t - r*, v = t + r*,
with a Dirichlet (reflecting) AdS boundary at r* = 0, plus matrix-pencil frequency extraction.
Independent of the spectral solvers (second-order finite differences in null coordinates).
"""
import numpy as np
from numba import njit
from scipy.integrate import solve_ivp
from model import BH


def tortoise_table(bh: BH, lam: float, rstar_min=-150.0, n=600001):
    """Return arrays (rstar, V) with r*(boundary)=0, increasing r*.  Uses sigma=r_h/r."""
    rh = bh.rh
    from spectral import _coeffs

    from scipy.integrate import cumulative_trapezoid
    ys = np.linspace(0.0, 60.0, n)
    sig = 1.0 - np.exp(-ys)
    Fv = _coeffs(bh, sig)[1]
    integrand = -rh / Fv * np.exp(-ys)
    rs = cumulative_trapezoid(integrand, ys, initial=0.0)
    keep = rs >= rstar_min
    sig, rs = sig[keep], rs[keep]
    return rs[::-1].copy(), sig[::-1].copy()   # increasing r*; V is evaluated exactly from sigma


@njit(cache=True)
def _evolve(Vgrid, nu, h, k_obs, u0idx_gauss, width, vc):
    """Grid: u_i = i h, v_j = (j - J) h with r* = (v-u)/2.  We store a rolling row in u.
    Vgrid[k] = V at r* = -k h/2 (k = i - j >= 0, k=0 boundary).  Returns psi at r* = -k_obs h/2 vs t."""
    K = Vgrid.shape[0]           # number of r* levels covered
    prev = np.zeros(K)            # psi(u_{i-1}, r*_k), k index = i - j
    cur = np.zeros(K)
    out = np.zeros(nu)
    # initial data on u=0: Gaussian in v, psi(0, v) ; v = -k h  (since u=0, v-u = -k h)
    for k in range(K):
        v = -k * h
        prev[k] = np.exp(-((v - vc) / width) ** 2)
    prev[0] = 0.0
    for i in range(1, nu):
        cur[0] = 0.0  # boundary k=0
        # k = i - j ; point N=(i,j): W=(i,j-1) -> k+1 in current row, E=(i-1,j) -> k-1 in prev row,
        # S=(i-1,j-1) -> k in prev row.  Fill k from large to small so W is ready.
        cur[K - 1] = prev[K - 3]  # near-horizon edge: V~0, psi = F(t + r*) (exact advection)
        for k in range(K - 2, 0, -1):
            W = cur[k + 1]
            E = prev[k - 1]
            S = prev[k]
            Vc = Vgrid[k]
            cur[k] = W + E - S - h * h * Vc * (W + E) / 8.0
        out[i] = cur[k_obs]
        for k in range(K):
            prev[k] = cur[k]
    return out


def evolve(bh: BH, lam: float, h=0.05, T=150.0, rstar_obs=-2.0, width=2.0, vc=-20.0, rstar_min=-200.0):
    from spectral import _coeffs
    rs, sg = tortoise_table(bh, lam, rstar_min=rstar_min - 5)
    K = int(round(-rstar_min / (h / 2)))
    kk = np.arange(K)
    rgrid = -kk * h / 2
    sig = np.interp(rgrid, rs, sg)  # sigma(r*) is smooth: interpolate it, not the singular V
    _, Fv, _, Gv, _, _ = _coeffs(bh, np.maximum(sig, 1e-300))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        Vg = Fv * (lam + Gv / sig**2) / bh.rh**2
    Vg[0] = 0.0
    nu = int(round(T / h))         # u steps; at fixed r*, t = u + r* advances h per u-step
    k_obs = int(round(-rstar_obs / (h / 2)))
    psi = _evolve(Vg, nu, h, k_obs, 0, width, vc)
    t = np.arange(nu) * h + rstar_obs   # t = (u+v)/2 = u + r*
    return t, psi


def matrix_pencil(t, y, p=4, L=None):
    """Complex frequencies (e^{-i w t}) of the p dominant damped exponentials in uniformly sampled y."""
    dt = t[1] - t[0]
    n = len(y)
    L = L or n // 3
    Y = np.array([y[i:i + L + 1] for i in range(n - L)])
    U, S, Vh = np.linalg.svd(Y, full_matrices=False)
    Vp = Vh[:p].conj().T
    V1, V2 = Vp[:-1], Vp[1:]
    z = np.linalg.eigvals(np.linalg.pinv(V1) @ V2)
    w = 1j * np.log(z) / dt
    return w[np.argsort(-w.imag)]
