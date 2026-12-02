"""Publication figures (vector PDF) from the cached results/*.json."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from ckpt import C, ROOT

_HERE = os.path.dirname(os.path.abspath(__file__))
# figures go to $FIG_DIR if set, else to ../paper/figs (manuscript tree) or ../figures (code release)
OUT = os.environ.get("FIG_DIR") or (os.path.join(_HERE, "..", "paper", "figs") if os.path.isdir(os.path.join(_HERE, "..", "paper"))
                                    else os.path.join(_HERE, "..", "figures"))
os.makedirs(OUT, exist_ok=True)
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"   # validated categorical order
GRAY = "#666666"
# Computer Modern throughout, to match the text of the article
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
                     "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9,
                     "legend.fontsize": 7.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.4, "lines.markersize": 4, "legend.frameon": False,
                     "legend.handlelength": 1.8, "legend.borderaxespad": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5})


def J(name):
    with open(os.path.join(ROOT, name + ".json")) as fh:
        return json.load(fh)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=150)
    plt.close(fig)


def letter(ax, s, x=-0.02):
    """Panel label (a), (b), ... above the top left corner of the axes."""
    ax.text(x, 1.03, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=10)


def fig_convergence():
    e = J("E1_convergence")
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    sty = [("Full1_L2", C1, "config. A, $L=2$"), ("SAdS_rp1_L0", C2, r"SAdS, $r_+=L_{\rm AdS}$, $L=0$"),
           ("Schw_L2", C3, "Schwarzschild, $L=2$")]
    for k, col, lab in sty:
        N = np.array(e[k]["N"])
        if e[k]["ef"]:
            y = np.array(e[k]["ef"]); m = y > 1e-15
            ax.semilogy(N[m], y[m], "-o", color=col, ms=3.2, label=lab + " (EF)")
        y = np.array(e[k]["hyp"]); m = y > 1e-15
        ax.semilogy(N[m], y[m], "--s", color=col, ms=3.2, mfc="white", label=lab + " (HYP)")
    ax.set_xlabel("$N$ (Chebyshev nodes)"); ax.set_ylabel(r"$|\delta\omega|/|\omega|$")
    ax.set_ylim(1e-15, 1e3); ax.set_yticks([1e0, 1e-3, 1e-6, 1e-9, 1e-12, 1e-15])
    ax.legend(loc="upper right", fontsize=7.5)
    save(fig, "fig_convergence")


def fig_spectra():
    rows = J("E2_spectra")["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7), sharex=True, sharey=True)
    cols = {0.05: C1, 0.15: C2, 0.25: C3, 0.4: C4}
    mk = {2: "o", 3: "s", 4: "^"}
    for r in rows:
        for ax, key in zip(axs, ("paper", "exact")):
            w = C(r[key])
            if w is None:
                continue
            ax.plot(w.real, -w.imag, mk[r["L"]], color=cols[r["l"]], mec="white", mew=0.5, ms=5.5)
    for ax, t, s in zip(axs, ("Eikonal formula as printed, Eq. (7.3)", "Converged spectrum (this work)"), "ab"):
        ax.set_title(t); ax.set_xlabel(r"$M\,{\rm Re}\,\omega$"); letter(ax, f"({s})")
    axs[0].set_ylabel(r"$-M\,{\rm Im}\,\omega$"); axs[1].tick_params(labelleft=True)
    axs[0].set_xlim(0.5, 2.75); axs[0].set_ylim(-0.05, 2.3)
    h = [Line2D([], [], color=c, marker="o", ls="", label=fr"$\ell={l}$") for l, c in cols.items()]
    h += [Line2D([], [], color=GRAY, marker=m, ls="", mfc="none", label=f"$L={L}$") for L, m in mk.items()]
    axs[1].legend(handles=h, loc="upper left", ncol=2, columnspacing=1.0)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_spectra")


def fig_eikonal():
    e = J("E3_eikonal")
    a, fl, vp = e["Full1"], e["Full1_flat"], e["vsP"]
    L = np.array(a["L"])
    w = np.array(C(a["w0"])); cp = np.array(C(a["cardoso"])); pp = np.array(C(a["paper"]))
    wf = np.array(C(fl["w0"])); cf = np.array(C(fl["cardoso"]))
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.5))
    ax = axs[0]
    ax.plot(L, w.real, "-o", color=C1, ms=3.5, label="converged, AdS"); ax.plot(L, cp.real, "--", color=C2, label="eikonal (corrected)")
    ax.plot(L, pp.real, ":", color=C4, lw=1.8, label="eikonal, Eq. (7.3)"); ax.plot(L, wf.real, "-s", color=C3, ms=3, label="converged, $P=0$")
    ax.set_xlabel("$L$"); ax.set_ylabel(r"$M\,{\rm Re}\,\omega_{L0}$"); ax.set_ylim(0, 11.5); ax.legend(loc="upper left", fontsize=7)
    ax = axs[1]
    # damping below the double-precision floor: replace by the 50-digit values of R3
    mp = {m["L"]: float(m["im"]) for m in J("R3_trapped_mp")["mp"]}
    dmp = -np.array([mp.get(int(l), w.imag[i]) for i, l in enumerate(L)])
    ax.semilogy(L, dmp, "-o", color=C1, ms=3.5); ax.semilogy(L, -cp.imag, "--", color=C2); ax.semilogy(L, -pp.imag, ":", color=C4, lw=1.8)
    ax.semilogy(L, -wf.imag, "-s", color=C3, ms=3)
    bad = L >= 25
    ax.semilogy(L[bad], abs(w.imag[bad]), "x", color=GRAY, ms=4.5, mew=1.0, label="double precision")
    ax.axhline(1e-13, color=GRAY, lw=0.7, ls="-.")
    ax.text(1.5, 3e-13, "double-precision floor", fontsize=7, color=GRAY)
    ax.legend(loc="lower left", fontsize=7)
    ax.set_xlabel("$L$"); ax.set_ylabel(r"$-M\,{\rm Im}\,\omega_{L0}$"); ax.set_ylim(1e-20, 1)
    ax.set_yticks([1e0, 1e-5, 1e-10, 1e-15, 1e-20])
    ax = axs[2]
    P = np.array(vp["P"]); w0 = np.array(C(vp["w0"]))
    for key, col, ls, lab in (("cardoso", C2, "--", "corrected"), ("paper", C4, ":", "Eq. (7.3)")):
        ww = np.array(C(vp[key]))
        ax.semilogy(P, 100 * abs(ww - w0) / abs(w0), ls, color=col, marker="o", ms=2.5, label=lab)
    ax.semilogy(P, 100 * abs(w0.imag) / abs(w0), "-", color=C1, lw=1.0, label=r"$100\,|{\rm Im}\,\omega|/|\omega|$")
    ax.set_xlabel(r"$P\,M^2$"); ax.set_ylabel(r"error at $L=2$ (%)"); ax.legend(loc="lower right", fontsize=7)
    for ax, s in zip(axs, "abc"):
        letter(ax, f"({s})")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_eikonal")


def fig_timedomain():
    e = J("E7_timedomain")
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for k, col, lab in (("L0", C1, "$L=0$"), ("L2", C2, "$L=2$")):
        t = np.array(e[k]["t"]); p = np.array(e[k]["psi"]); w0 = C(e[k]["spectral"])[0]
        ax.semilogy(t, np.abs(p) + 1e-300, color=col, lw=1.0, label=lab)
        m = (t > 30) & (t < 40)
        A = np.median(np.abs(p[m]) / np.exp(w0.imag * t[m]))
        tt = np.linspace(15, 110, 50)
        ax.semilogy(tt, 2 * A * np.exp(w0.imag * tt), "--", color=GRAY, lw=0.8)
    ax.set_ylim(1e-9, 2); ax.set_xlim(0, 80)
    ax.set_xlabel("$t/M$"); ax.set_ylabel(r"$|\psi(t, r_*=-M)|$"); ax.legend(loc="upper right")
    save(fig, "fig_timedomain")


def fig_holo():
    e = J("E4_holo"); iso = e["isobar"]; Tc0 = e["crit_base"]["Tc"]
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.5))
    r = iso["0.1"]; T = np.array(r["T"]); rh = np.array(r["rh"]); Tc1 = Tc0 / 0.9
    axs[0].plot(rh, T / Tc1, color=C1)
    axs[0].axhline(r["Tstar"] / Tc1, color=GRAY, lw=0.7, ls=":")
    axs[0].set_xlabel(r"$r_h/M_{\rm ref}$"); axs[0].set_ylabel("$T/T_c$"); axs[0].set_ylim(0.85, 1.25)
    axs[0].text(4.2, r["Tstar"] / Tc1 - 0.045, "$T_*$", fontsize=9, color=GRAY)
    for ax, key, L in ((axs[1], "w0", 0), (axs[2], "w0_L2", 2)):
        for l, col, mk, ms in (("0.0", C1, "o", 3.4), ("0.1", C2, "s", 1.6), ("0.3", C3, "^", 1.6)):
            rr = iso[l]; T = np.array(rr["T"]); w = np.array(C(rr[key])); Tc = Tc0 / (1 - float(l))
            ax.plot(T / Tc, -w.imag / T, mk, color=col, ms=ms, mfc="none" if l == "0.0" else col,
                    mew=0.6, ls="", markevery=2, label=fr"$\ell={l}$")
            ax.axvline(rr["Tstar"] / Tc, color=GRAY, lw=0.7, ls=":")
        ax.set_xlim(0.9, 1.15); ax.set_xlabel("$T/T_c$"); ax.set_ylabel(fr"$-{{\rm Im}}\,\omega_{{{L}0}}/T$")
        ax.set_title(f"$L={L}$")
    axs[1].legend(loc="lower right", markerscale=1.6, handletextpad=0.3)
    for ax, s in zip(axs, "abc"):
        letter(ax, f"({s})")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_holo")


def fig_kernels():
    e = J("E5_kernels")
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
    ax = axs[0]
    for L, col in ((0, C1), (1, C2), (2, C3)):
        k = e[f"K_L{L}"]; r = np.array(k["r"]); d = np.abs(np.array(C(k["dens"])))
        m = r < 12
        ax.plot(r[m], d[m] / d[m].max(), "-", color=col, label=f"$|k_{{{L}0}}(r)|$")
    dv = e["dVdg"]; r = np.array(dv["r"]); g = np.abs(np.array(dv["L2"]))
    ax.plot(r, g / g.max(), ":", color=GRAY, lw=1.6, label=r"$|\partial_g V_{L=2}|$, fixed $r$")
    ax.set_xlabel("$r/M$"); ax.set_ylabel("normalized"); ax.set_xlim(1.8, 12); ax.legend(loc="upper right")
    ax = axs[1]
    for c, ls, mk in (("3.0", "-", "o"), ("8.0", "--", "s")):
        b = e[f"bump_c{c}"]; h = np.array(b["h"]); d = np.array(b["drift"]); m = h >= 1e-5
        for n, col in list(enumerate((C1, C2, C3)))[:d.shape[1]]:
            ax.loglog(h[m], d[m, n], ls, marker=mk, color=col, ms=2.8, mfc="white" if c == "8.0" else col,
                      label=f"$n={n}$" if c == "3.0" else None)
    ax.loglog(h[m], h[m], ":", color=GRAY, lw=0.8)
    ax.text(1.5e-5, 2e-1, "solid: $r_0=3M$\ndashed: $r_0=8M$", fontsize=7.5, va="top")
    ax.set_xlabel(r"bump height $\epsilon$"); ax.set_ylabel(r"$|\delta\omega_{2n}|\,M$"); ax.legend(loc="lower right")
    for ax, s in zip(axs, "ab"):
        letter(ax, f"({s})")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_kernels")


def fig_inverse():
    e, e0 = J("E6b_inverse_angle"), J("E6_inverse")
    d = J("E6c_degeneracy_angle")["curve"]
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.6))
    g = np.array([x["g"] for x in d]); a = np.array([x["a"] for x in d])
    l = np.array([x["l"] for x in d]); P = np.array([x["P"] for x in d])
    ax = axs[0]
    ax.plot(g, l / 0.1, "-", color=C1, label=r"$\ell/\ell_0$"); ax.plot(g, a / 0.05, "--", color=C2, label=r"$\alpha_s/\alpha_{s0}$")
    ax.plot(g, P / 0.005, ":", color=C3, lw=1.8, label="$P/P_0$"); ax.axvline(0.4, color=GRAY, lw=0.6)
    ax.set_xlabel(r"$g/M$"); ax.set_ylabel("ratio to true value"); ax.legend(loc="lower left")
    ax = axs[1]
    w00 = np.array([C(x["w00"]) for x in d]); w21 = np.array([C(x["w21"]) for x in d]); T = np.array([x["T"] for x in d])
    i0 = np.argmin(abs(g - 0.4))
    ax.plot(g, 100 * (w00.imag / w00[i0].imag - 1), "-", color=C1, label=r"${\rm Im}\,\omega_{00}$")
    ax.plot(g, 100 * (w21.imag / w21[i0].imag - 1), "--", color=C2, label=r"${\rm Im}\,\omega_{21}$")
    ax.plot(g, 100 * (T / T[i0] - 1), ":", color=C3, lw=1.8, label="$T$")
    r5 = J("R5_mode_order")
    lst = np.array(C(r5["least0"])); cg = g < 0.96 - 1e-9
    fg = np.array([f["g"] for f in r5["fine"]])
    fim = np.array([max(C(f["os0"]).imag, C(f["pd0"]).imag if f["pd0"] else -np.inf) for f in r5["fine"]])
    gg = np.concatenate([g[cg], fg]); im = np.concatenate([lst.imag[cg], fim])
    ax.plot(gg, 100 * (im / w00[i0].imag - 1), "-", color=GRAY, lw=0.8, label="least damped, $L=0$")
    ax.axvline(r5["g_cross_L0"], color=GRAY, lw=0.6, ls=":")
    ax.axhline(0, color=GRAY, lw=0.6); ax.axvline(0.4, color=GRAY, lw=0.6)
    ax.set_xlabel(r"$g/M$"); ax.set_ylabel("change along curve (%)"); ax.legend(loc="lower left", fontsize=7)
    ax = axs[2]
    names = [(e["mc"], "S2a_angle+w20+w21", C2, "S2"), (e0["mc"], "D3_w00+w10+w20", C1, "S3"), (e["mc"], "S4a_S3+angle+T", C3, "S4")]
    x = np.arange(4); wdt = 0.26
    for j, (mc, nm, col, lab) in enumerate(names):
        ax.bar(x + (j - 1) * wdt, np.array(mc[f"{nm}|0.001"]["median_rel"]) / 1e-3, wdt * 0.9, color=col, label=f"set {lab}",
               zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(["$g$", r"$\alpha_s$", r"$\ell$", "$P$"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(r"error amplification at $\eta=10^{-3}$"); ax.set_ylim(0, 72)
    ax.legend(loc="upper right", handlelength=1.0)
    for ax, s in zip(axs, "abc"):
        letter(ax, f"({s})")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_inverse")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["convergence", "spectra", "eikonal", "timedomain", "holo", "kernels", "inverse"]
    for t in todo:
        globals()["fig_" + t]()
        print("ok", t)
