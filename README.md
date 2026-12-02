# Quasinormal modes of Hayward-Kalb-Ramond AdS black holes with a cloud of strings

Code and data for the article

> Y. Alipour and R. Pourgholi, *Quasinormal Modes of Hayward-Kalb-Ramond AdS Black Holes with a Cloud of Strings: Exact Spectral Reduction, Holographic Thermalization and Parameter Inference*, submitted to the Journal of Holography Applications in Physics.

The black hole is the one introduced by I. Sakalli, J. Holography Appl. Phys. 7(1), 15-39 (2027), DOI [10.22128/jhap.2026.3332.1207](https://doi.org/10.22128/jhap.2026.3332.1207).

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Background geometry, the two Chebyshev spectral solvers, the characteristic time-domain code and one script per experiment |
| `results/` | The numerical results behind every table and figure (JSON), as produced by the scripts |
| `figures/` | The figures of the article (PDF and PNG), produced by `code/figs.py` |

Main modules in `code/`:

* `model.py`: the lapse function, horizons, photon sphere, critical impact parameter, eikonal formulas and the exact reduction `reduced()` of Proposition 1.
* `spectral.py`: Chebyshev collocation in ingoing Eddington-Finkelstein coordinates (`ef_*`) and an independent hyperboloidal scheme (`hyp_*`); `qnms()` keeps only modes that agree at two resolutions.
* `timedomain.py`: Gundlach-Price-Pullin characteristic scheme (compiled with Numba) and matrix-pencil frequency extraction.
* `ckpt.py`: checkpointing; every experiment writes `results/<name>.json` and is skipped on a rerun.

## Installation

Python 3.10 or later.

```
git clone https://github.com/yasinalipour1981/hkr-ads-qnm.git
cd hkr-ads-qnm
pip install -r requirements.txt
```

Tested with Python 3.10.11, NumPy 2.2.6, SciPy 1.15.3, Matplotlib 3.10.9, joblib 1.5.3, Numba 0.66.0, mpmath 1.3.0 and SymPy 1.14.0.

## Running

```
python run_all.py            # all computations, then the figures
python run_all.py --tests    # benchmark checks only
```

The results of a complete run are already in `results/`, so `run_all.py` only redraws the figures. Delete a file in `results/` to recompute that step, or delete all of them for a full run. Single experiments can also be run from `code/`, for example `python exp_inverse.py E6b` or `python exp_review.py R3`.

A full run takes about 17 minutes on a 32-core workstation. Most of this time is spent in the Monte Carlo runs (E6, E6b) and the 50-digit computation (R3). The environment variable `QNM_JOBS` sets the number of processes for these steps (default: all cores).

## Where each result comes from

| Article | Script | Result file |
|---|---|---|
| Table 1, Fig. 1 (validation and convergence) | `exp_spectra.py` (E1), `test_validate.py` | `E1_convergence.json` |
| Table 3 (converged L=2 spectra against the eikonal formula) | `table3.py` | `table3_spectra.json` |
| Fig. 2 (converged spectrum against the eikonal formula) | `exp_spectra.py` (E2) | `E2_spectra.json` |
| Fig. 3 (slowest mode against L, error against P) | `exp_spectra.py` (E3), `exp_review.py` (R3) | `E3_eikonal.json`, `R3_trapped_mp.json` |
| Fig. 4 (time-domain ringdown) | `exp_td.py` (E7) | `E7_timedomain.json` |
| Fig. 5, Sec. 4.4 (isobars, relaxation rate, entropy convention) | `exp_holo.py` (E4), `exp_review.py` (R4, R6) | `E4_holo.json`, `R4_entropy.json`, `R6_common_T.json` |
| Fig. 6, Eqs. (3.4) and (3.5) (kernels, bumps, parameter derivatives) | `exp_inverse.py` (E5), `exp_review.py` (R2) | `E5_kernels.json`, `R2_param_derivs.json` |
| Table 4, Fig. 7 (inverse problem) | `exp_inverse.py` (E6, E6b, E6c), `exp_review.py` (R5) | `E6_inverse.json`, `E6b_inverse_angle.json`, `E6c_degeneracy_angle.json`, `R5_mode_order.json` |
| Sec. 4.2 (distance of the converged modes from the eikonal values) | `exp_review.py` (R1) | `R1_eik_nearest.json` |

E6 uses the critical impact parameter as the shadow datum and E6b the shadow angle of a distant static observer; the article reports E6b and quotes E6 for comparison.

## Units and conventions

G = c = hbar = k_B = 1 and M = 1 unless stated otherwise. A black hole is `BH(g, a, l, P, M)` with Hayward length `g`, cloud-of-strings parameter `a` (alpha_s), Kalb-Ramond parameter `l` (ell) and pressure `P`. Configuration A of the article is `BH(g=0.4, a=0.05, l=0.1, P=0.005)`.

## License and citation

The code is released under the MIT License (see `LICENSE`). If you use it, please cite the article above; citation metadata are in `CITATION.cff`.

Contact: Yasin Alipour, School of Mathematics and Computer Science, Damghan University, ya.alipour@du.ac.ir
