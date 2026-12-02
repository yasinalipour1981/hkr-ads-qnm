"""Tiny checkpoint helper: every experiment stores its result in results/<name>.json and is
skipped on rerun, so an interrupted pipeline resumes where it stopped."""
import json, os, time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(ROOT, exist_ok=True)


def _enc(o):
    if isinstance(o, complex) or isinstance(o, np.complexfloating):
        return {"re": float(o.real), "im": float(o.imag)}
    if isinstance(o, np.ndarray):
        return _enc(o.tolist())
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, dict):
        return {k: _enc(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_enc(v) for v in o]
    return o


def cached(name, fn, force=False):
    path = os.path.join(ROOT, name + ".json")
    if os.path.exists(path) and not force:
        with open(path) as fh:
            return json.load(fh)
    t0 = time.time()
    res = _enc(fn())
    res = {"_seconds": round(time.time() - t0, 2), **res} if isinstance(res, dict) else res
    with open(path + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(path + ".tmp", path)
    with open(os.path.join(ROOT, "LOG.txt"), "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} done {name} in {time.time()-t0:.1f}s\n")
    return res


def C(d):
    """decode {'re','im'} -> complex (recursively for lists)."""
    if isinstance(d, dict) and set(d) == {"re", "im"}:
        return complex(d["re"], d["im"])
    if isinstance(d, list):
        return [C(x) for x in d]
    return d
