"""One base per process. Store block-level joint totals, with paired noise scales."""
import hashlib
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

from az.model import DATA, NAMES, load, noisy
import estimate
from measure import analyze

HERE = Path(__file__).resolve().parent
N, COPIES = 65536, 48
NOISE, SAMPLE, BOOT = 8624100, 8624200, 8624201
SIGMAS = (0., .002, .004)


def digest():
    h = hashlib.sha256((DATA/"models.npz").read_bytes())
    for file in ("forecast.py", "measure.py", "estimate.py", "trial.py", "report.py"):
        h.update((HERE/file).read_bytes())
    return h.hexdigest()


def weights(b, n=COPIES):
    w = load(NAMES[b])
    return list(zip([w]*n, *(noisy(w, s, n, NOISE+b) for s in SIGMAS[1:])))


def inputs(i, root=SAMPLE):
    return np.random.default_rng([root, i]).standard_normal((N, 10))


def collect(rows):
    return {key: np.asarray([[r[key] for r in row] for row in rows]) for key in rows[0][0]}


def run(b):
    assert torch.get_num_threads() <= 2 and not torch.cuda.is_available()
    tic = time.perf_counter()
    models = weights(b)
    name = NAMES[b]
    digest0 = digest()
    cold = time.perf_counter()
    for grid in estimate.GRIDS:
        estimate.canonical(*grid)
    cold = time.perf_counter()-cold
    obs, estim = [], []
    times = []
    for j, ws in enumerate(models):
        i = b*COPIES+j
        t0 = time.process_time()
        x = inputs(i)
        obs.append([analyze(w, x) for w in ws])
        t1 = time.process_time()
        est = [estimate.methods(w, i) for w in ws[1:]]
        t2 = time.process_time()
        for s, w in enumerate(ws[1:]):
            hits, work, eligible = estimate.reference(w, i, s)
            est[s].update(hits=hits, iid_work=work, iid_n=eligible)
        estim.append(est)
        times.append([t1-t0, t2-t1, time.process_time()-t2])
        if (j+1) % 12 == 0:
            print("Progress", name, j+1, "CPU_s wall_s", round(time.process_time(), 3),
                  round(time.perf_counter()-tic, 3), "peak_KiB", resource.getrusage(0).ru_maxrss, flush=True)
    raw = {**collect(obs), **collect(estim)}
    assert all(np.isfinite(v).all() for k, v in raw.items() if k != "forecast_digest")
    assert digest() == digest0 and resource.getrusage(0).ru_maxrss < 4*1024**2
    total = [time.process_time(), time.perf_counter()-tic, resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/(name+".npz"), **raw, cpu=times, total=total, cold=cold, digest=digest0)


if __name__ == "__main__":
    run(int(sys.argv[1]))
