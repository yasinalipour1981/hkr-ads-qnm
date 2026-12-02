"""Run every computation of the paper in order.

Each step stores its result in results/<name>.json and is skipped on a rerun, so an
interrupted run resumes where it stopped. Delete a JSON file to recompute that step.

    python run_all.py            # all computations, then the figures
    python run_all.py --tests    # validation scripts only (a few seconds)
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "code")

STEPS = [
    ("Convergence, Fig. 2 spectra and eikonal comparison (E1-E3)", ["exp_spectra.py"]),
    ("Converged L=2 spectra of Table 3", ["table3.py"]),
    ("Time-domain ringdown (E7)", ["exp_td.py"]),
    ("Isobars and holographic relaxation (E4)", ["exp_holo.py"]),
    ("Sensitivity kernels and inverse problem (E5, E6, E6b, E6c)", ["exp_inverse.py", "E5", "E6", "E6b", "E6c"]),
    ("Additional checks (R1-R6)", ["exp_review.py", "R1", "R2", "R3", "R4", "R5", "R6"]),
    ("Figures", ["figs.py"]),
]
TESTS = [("Benchmarks (Schwarzschild, Schwarzschild-AdS)", ["test_validate.py"]),
         ("Time-domain check", ["test_td.py"])]


def run(steps, cwd):
    for title, cmd in steps:
        t0 = time.time()
        print(f"== {title}", flush=True)
        r = subprocess.run([sys.executable] + cmd, cwd=cwd)
        if r.returncode != 0:
            sys.exit(f"step failed: {' '.join(cmd)}")
        print(f"   done in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    if "--tests" in sys.argv:
        run(TESTS, CODE)
    else:
        run(STEPS, CODE)
