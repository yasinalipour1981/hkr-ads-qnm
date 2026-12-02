"""Background geometry of the Hayward-Kalb-Ramond-AdS black hole with a cloud of strings.

f(r) = s*[a0 - 2 M r^2/(r^3+g^3) + c r^2],  s = 1/(1-l), a0 = 1-alpha_s, c = 8 pi P/3.
Static metric ds^2 = -f dt^2 + dr^2/f + r^2 dOmega^2 (I. Sakalli, J. Holography Appl. Phys. 7(1), 15-39, 2027).
"""
from dataclasses import dataclass, replace
from functools import cached_property
import numpy as np


@dataclass(frozen=True)
class BH:
    g: float = 0.0      # Hayward length
    a: float = 0.0      # cloud-of-strings parameter alpha_s
    l: float = 0.0      # Kalb-Ramond Lorentz-violation parameter ell
    P: float = 0.0      # pressure, P = -Lambda/(8 pi)
    M: float = 1.0      # mass parameter

    # derived constants
    @property
    def s(self): return 1.0 / (1.0 - self.l)
    @property
    def a0(self): return 1.0 - self.a
    @property
    def c(self): return 8.0 * np.pi * self.P / 3.0

    def with_(self, **kw):
        return replace(self, **kw)

    # lapse and derivatives
    def f(self, r):
        r = np.asarray(r, dtype=float)
        return self.s * (self.a0 - 2 * self.M * r**2 / (r**3 + self.g**3) + self.c * r**2)

    def fp(self, r):
        r = np.asarray(r, dtype=float)
        g3 = self.g**3
        return self.s * (-2 * self.M * r * (2 * g3 - r**3) / (r**3 + g3)**2 + 2 * self.c * r)

    def fpp(self, r):
        r = np.asarray(r, dtype=float)
        g3 = self.g**3
        D = r**3 + g3
        # d/dr [ r (2g3 - r^3) / D^2 ]
        num = (2 * g3 - 4 * r**3) * D - r * (2 * g3 - r**3) * 6 * r**2
        return self.s * (-2 * self.M * num / D**3 + 2 * self.c)

    def horizons(self):
        """Positive real roots of h(r)(r^3+g^3)=0, a degree-5 polynomial."""
        c, a0, g3, M = self.c, self.a0, self.g**3, self.M
        # c r^5 + a0 r^3 + (c g3 - 2M) r^2 + a0 g3 = 0
        coef = [c, 0.0, a0, c * g3 - 2 * M, 0.0, a0 * g3]
        while abs(coef[0]) == 0.0:
            coef = coef[1:]
        rts = np.roots(coef)
        rts = np.sort(rts[(abs(rts.imag) < 1e-9) & (rts.real > 0)].real)
        # polish
        out = []
        for r in rts:
            for _ in range(30):
                d = self.f(r) / self.fp(r)
                r -= d
                if abs(d) < 1e-15 * max(1, r):
                    break
            out.append(r)
        return np.array(out)

    @cached_property
    def rh(self):
        h = self.horizons()
        if len(h) == 0:
            raise ValueError("no horizon: naked configuration")
        return float(h[-1])

    def T(self):
        return float(self.fp(self.rh) / (4 * np.pi))

    def kappa(self):
        return float(self.fp(self.rh) / 2)

    @property
    def L_ads(self):
        """Effective AdS radius of f: f ~ r^2/L^2 at large r."""
        return np.inf if self.c == 0 else float(np.sqrt(1.0 / (self.s * self.c)))

    # null geodesics
    def r_ph(self):
        """Photon sphere: 2 f - r f' = 0 (independent of l and P)."""
        from scipy.optimize import brentq
        F = lambda r: 2 * self.f(r) - r * self.fp(r)
        rh = self.rh
        rr = np.linspace(rh * 1.0001, 20 * max(rh, 1), 4000)
        v = F(rr)
        i = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        return float(brentq(F, rr[i[0]], rr[i[0] + 1], xtol=1e-15))

    def b_crit(self):
        rp = self.r_ph()
        return float(rp / np.sqrt(self.f(rp)))

    # eikonal formulas
    def eikonal(self, L, n, form="paper"):
        """Eikonal QNM.  form='paper': the eikonal formula Eq. (7.3) quoted in the article,
        w = L*Omega - i(n+1/2) sqrt(f (2f/r^2 - f'')).
        form='cardoso': w = (L+1/2)*Omega - i(n+1/2) sqrt(f(2f - r^2 f'')/(2 r^2))."""
        rp = self.r_ph()
        fv, fpp = self.f(rp), self.fpp(rp)
        Om = np.sqrt(fv) / rp
        if form == "paper":
            lam = np.sqrt(fv * (2 * fv / rp**2 - fpp))
            return L * Om - 1j * (n + 0.5) * lam
        lam = np.sqrt(fv * (2 * fv - rp**2 * fpp) / (2 * rp**2))
        return (L + 0.5) * Om - 1j * (n + 0.5) * lam

    # thermodynamics (extended phase space, Bekenstein-Hawking entropy)
    def mass_from_rh(self, rh):
        """M such that f(rh)=0 at fixed (g, a, l, P)."""
        return (rh**3 + self.g**3) * (self.a0 + self.c * rh**2) / (2 * rh**2)

    def at_rh(self, rh):
        return self.with_(M=float(self.mass_from_rh(rh)))


def reduced(bh: BH, L: int):
    """Exact spectral reduction (Sec. 3 of our paper).

    The scalar problem on (g, a, l, P, M) with angular number L equals the problem on a
    Hayward-AdS lapse h~ = 1 - 2 M~ r^2/(r^3+g^3) + r^2/L~^2 (a=l=0) with
    M~ = M/a0, L~^2 = 1/(c/a0), and non-integer angular eigenvalue
    lam_eff = L(L+1)(1-l)/(1-a); frequencies map as w = K w~ with K = (1-a)/(1-l),
    and T = K T~, so w/T = w~/T~.
    Returns (bh_tilde, lam_eff, K).
    """
    a0, sl = bh.a0, 1.0 - bh.l
    bt = BH(g=bh.g, a=0.0, l=0.0, P=bh.P / a0, M=bh.M / a0)
    lam = L * (L + 1) * sl / a0
    return bt, lam, a0 / sl
