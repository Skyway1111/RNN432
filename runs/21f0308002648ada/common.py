import hashlib
import io
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FLAGS = ("-march=native", "-mprefer-vector-width=512", "-fopenmp-simd", "-fno-math-errno")
SCALES = np.array([0.002, 0.004, 0.])


def archive():
    source = "e446af8670b16cb9cb44cd9d18c63e25e04e9b46:runs/2231b09a2ca17ca1/late_end.npz"
    raw = subprocess.check_output(["git", "show", source])
    with np.load(io.BytesIO(raw)) as z:
        assert z["steps"][-1] == 1048576 and z["arms"][0] == "N"
        w = z["w"][:, 0, -1].astype(float)
    assert w.shape == (192, 432) and np.isfinite(w).all()
    return w


def persist(name, *, timings=(), **arrays):
    path = ROOT / (name + ".npz")
    if path.exists():
        with np.load(path) as z:
            assert z.keys() == arrays.keys()
            for key, val in arrays.items():
                if key not in timings:
                    np.testing.assert_array_equal(z[key], val, err_msg=key)
        action = "MATCH"
    else:
        np.savez_compressed(path, **arrays)
        action = "SAVE"
    h = hashlib.sha256()
    for key,a in arrays.items():
        if key not in timings:
            h.update(np.ascontiguousarray(a).tobytes())
    print(action, name, h.hexdigest())


def copies(w, i, key=5431000):
    return np.ascontiguousarray(w + SCALES[:, None] * np.random.default_rng([key, i]).normal(size=432))
