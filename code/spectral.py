"""Chebyshev collocation solvers for scalar quasinormal modes.

Two independent formulations:
  ef_*   : ingoing Eddington-Finkelstein, z = r_h/r, R = z^3 u  (AdS only) -> A u = w B u
  hyp_*  : hyperboloidal slicing t = tau - H(r*), sigma = r_h/r, first-order system
           d_tau (phi, chi) = Mop (phi, chi), energy norm Gram matrix G.
           AdS : H' = sigma^2, psi = r R = sigma^2 phi, Dirichlet (normalizable) boundary.
           flat: H' = 2 sigma^2 - 1 (outgoing at null infinity), psi = phi.
"""
import numpy as np
import scipy.linalg as sla
from model import BH


def cheb(N):
    """Nodes sigma_j = (1 - cos(pi j/N))/2 on [0,1] (sigma_0=0, sigma_N=1), D1, D2, CC weights."""
    j = np.arange(N + 1)
    x = np.cos(np.pi * j / N)
    c = np.ones(N + 1); c[0] = c[-1] = 2.0
    c = c * (-1.0) ** j
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    s = (1.0 - x) / 2.0
    D1 = -2.0 * D
    D2 = D1 @ D1
    # Clenshaw-Curtis weights on [-1,1] then scaled to [0,1]
    th = np.pi * j / N
    w = np.zeros(N + 1); v = np.ones(N - 1)
    if N % 2 == 0:
        w[0] = w[N] = 1.0 / (N**2 - 1)
        for k in range(1, N // 2):
            v -= 2.0 * np.cos(2 * k * th[1:-1]) / (4 * k * k - 1)
        v -= np.cos(N * th[1:-1]) / (N**2 - 1)
    else:
        w[0] = w[N] = 1.0 / N**2
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2.0 * np.cos(2 * k * th[1:-1]) / (4 * k * k - 1)
    w[1:-1] = 2.0 * v / N
    return s, D1, D2, w / 2.0


_CHEB = {}
def cheb_c(N):
    if N not in _CHEB:
        _CHEB[N] = cheb(N)
    return _CHEB[N]


def _coeffs(bh: BH, sig):
    """Closed forms (no cancellation) of F=sig^2 f, F', G=sig r_h f'(r), (2F-G)/sig^2, F'/sig."""
    rh, M, g3, s, a0, c = bh.rh, bh.M, bh.g**3, bh.s, bh.a0, bh.c
    D = rh**3 + g3 * sig**3
    F = s * (a0 * sig**2 - 2 * M * rh**2 * sig**3 / D + c * rh**2)
    Fp = s * (2 * a0 * sig - 6 * M * rh**5 * sig**2 / D**2)
    G = s * (-2 * M * rh**2 * sig**3 * (2 * g3 * sig**3 - rh**3) / D**2 + 2 * c * rh**2)
    E2 = s * (2 * a0 - 4 * M * rh**2 * sig / D + 2 * M * rh**2 * sig * (2 * g3 * sig**3 - rh**3) / D**2)
    Fps = s * (2 * a0 - 6 * M * rh**5 * sig / D**2)
    return rh, F, Fp, G, E2, Fps


# ---------------------------------------------------------------- EF (AdS)
def ef_matrices(bh: BH, lam: float, N: int):
    z, D1, D2, _ = cheb_c(N)
    rh, F, Fp, G, E2, Fps = _coeffs(bh, z)
    D = rh**3 + bh.g**3 * z**3
    s, a0, M, g3 = bh.s, bh.a0, bh.M, bh.g**3
    E0 = s * z * (6 * a0 - 12 * M * rh**2 * z / D + 6 * M * rh**2 * z * (2 * g3 * z**3 - rh**3) / D**2)
    A = (z * F)[:, None] * D2 + (6 * F - G)[:, None] * D1 + np.diag(E0 - lam * z)
    B = -2j * rh * (2 * np.eye(N + 1) + z[:, None] * D1)
    return A, B


def ef_eigs(bh, lam, N):
    A, B = ef_matrices(bh, lam, N)
    w = sla.eig(A, B, right=False)
    return w[np.isfinite(w)]


# ---------------------------------------------------------------- hyperboloidal
def hyp_operator(bh: BH, lam: float, N: int, want_gram=True):
    """Return (Mop, G, info).  omega = 1j * eig(Mop)."""
    sig, D1, D2, W = cheb_c(N)
    rh, F, Fp, G, E2, Fps = _coeffs(bh, sig)
    fph = float(bh.fp(rh))
    n1 = N + 1
    if bh.c > 0:  # ---------------- AdS, psi = sig^2 phi, constraint phi'(0)=0
        w = np.empty(n1)
        w[:-1] = rh * (1 - sig[:-1]**4) / F[:-1]
        w[-1] = 4.0 / fph
        P = np.zeros((n1, N)); P[1:, :] = np.eye(N)
        P[0, :] = -D1[0, 1:] / D1[0, 0]
        i = slice(1, None)
        sg = sig[i]
        Kphi = (F[i, None] * D2[i] + (Fp[i] + 4 * F[i] / sg)[:, None] * D1[i]) / rh
        Kphi[np.arange(N), np.arange(1, n1)] += (2 * Fps[i] + E2[i] - lam) / rh
        Kchi = -2 * sg[:, None]**2 * D1[i]
        Kchi[np.arange(N), np.arange(1, n1)] += -6 * sg
        Kphi /= w[i, None]; Kchi /= w[i, None]
        Mop = np.block([[np.zeros((N, N)), np.eye(N)], [Kphi @ P, Kchi @ P]])
        Gm = None
        if want_gram:
            Dpsi = np.diag(2 * sig) + sig[:, None]**2 * D1
            Gphi = Dpsi.T @ (W * F / rh)[:, None] * Dpsi + np.diag(W * (lam * sig**4 + G * sig**2) / rh)
            Gchi = np.diag(W * w * sig**4)
            Gm = sla.block_diag(P.T @ Gphi @ P, P.T @ Gchi @ P) / 2
    else:          # ---------------- asymptotically flat, psi = phi, H' = 2 sig^2 - 1
        f = np.where(sig > 0, F / np.where(sig > 0, sig, 1)**2, bh.s * bh.a0)
        w = np.empty(n1)
        w[:-1] = 4 * rh * (1 - sig[:-1]**2) / f[:-1]
        w[-1] = 8.0 / fph
        p, ps = F / rh, Fp / rh
        Gs2 = bh.s * (-2 * bh.M * rh**2 * sig * (2 * bh.g**3 * sig**3 - rh**3) / (rh**3 + bh.g**3 * sig**3)**2)
        q = lam / rh + Gs2 / rh
        gam, gams = 1 - 2 * sig**2, -4 * sig
        Kphi = (p[:, None] * D2 + ps[:, None] * D1 - np.diag(q)) / w[:, None]
        Kchi = (2 * gam[:, None] * D1 + np.diag(gams)) / w[:, None]
        Mop = np.block([[np.zeros((n1, n1)), np.eye(n1)], [Kphi, Kchi]])
        Gm = None
        if want_gram:
            Gphi = D1.T @ (W * p)[:, None] * D1 + np.diag(W * q)
            Gchi = np.diag(W * w)
            Gm = sla.block_diag(Gphi, Gchi) / 2
    return Mop, Gm


def hyp_eigs(bh, lam, N):
    Mop, _ = hyp_operator(bh, lam, N, want_gram=False)
    return 1j * sla.eig(Mop, right=False)


# ---------------------------------------------------------------- filtered spectrum
def qnms(bh: BH, lam: float, N=60, N2=None, method="ef", tol=1e-8, kmax=12):
    """Converged QNMs (Im w <= 0 branch with Re w >= 0) sorted by damping."""
    eig = ef_eigs if method == "ef" else hyp_eigs
    if method == "ef" and bh.c == 0:
        eig = hyp_eigs
    N2 = N2 or int(round(1.25 * N))
    w1, w2 = eig(bh, lam, N), eig(bh, lam, N2)
    w1 = w1[(w1.imag < 1e-10) & (w1.real > -1e-10) & (abs(w1) < 1e4)]
    keep = []
    for w in w1[np.argsort(-w1.imag)]:
        d = np.min(abs(w2 - w))
        if d < tol * max(1, abs(w)):
            if all(abs(w - k) > 1e-6 * max(1, abs(w)) for k in keep):
                keep.append(w)
        if len(keep) >= kmax:
            break
    return np.array(keep)


def fundamental(bh, L, N=60, method="ef", **kw):
    return qnms(bh, L * (L + 1), N=N, method=method, **kw)


def track(bh, lam, w_guess, N=60, method="ef"):
    """Eigenvalue of the discrete problem closest to w_guess (for continuation / Jacobians)."""
    eig = ef_eigs if (method == "ef" and bh.c > 0) else hyp_eigs
    w = eig(bh, lam, N)
    return w[np.argmin(abs(w - w_guess))]
