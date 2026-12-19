"""Independent iid Gaussian reference, FP64. Only used outside the estimator."""
from functools import cache

import numpy as np

from az.native import kernel, INT, F64, I32


@cache
def classify():
    return kernel(__file__, "classify", (INT, F64, F64, F64, F64, I32, I32, I32),
                  "-march=native", "-mprefer-vector-width=512", "-fopenmp")


def labels(w, x):
    n = len(x)
    assert n % 16 == 0 and x.shape == (n, 10)
    assert [v.shape for v in w] == [(16,), (16, 16), (10, 16)]
    p = np.empty(n, np.int32)
    q = np.empty_like(p)
    tag = np.empty_like(p)
    classify()(n, *w, x, p, q, tag)
    return p, q, tag


def reference(w, n, seed):
    """Independent halves. Total counts and hits by true class, terminal slot and arriving rank."""
    rng = np.random.default_rng(seed)
    hist = np.zeros((2, 2, 60), np.int64)
    for half in range(2):
        for i in range(0, n//2, 65536):
            x = rng.standard_normal((min(65536, n//2-i), 10))
            p, q, tag = labels(w, x)
            hist[half, 0] += np.bincount(tag, minlength=60)
            hist[half, 1] += np.bincount(tag[p == q], minlength=60)
    return hist.reshape(2, 2, 10, 2, 3)


def counts(w, n, seed):
    return int(reference(w, n, seed)[:, 1].sum())


def sparse_ops(w, x):
    """Counterfactual MACs per iid input if skipping h0 and every inactive state column."""
    h = np.zeros((len(x), 16))
    ops = 160*len(x)
    for t in range(10):
        h = np.maximum(0., h @ w.Wh.T + x[:, t, None]*w.Wi)
        ops += (16 if t < 9 else 10)*np.count_nonzero(h)
    return ops/len(x)


if __name__ == "__main__":
    from time import perf_counter, process_time
    import torch
    from az.model import load, NAMES, logits, noisy
    x = np.random.default_rng(2099999).standard_normal((8192, 10))
    r, s, t = x.argsort(1)[:, -3:].T
    last = np.maximum.reduce([r, s, t])
    found = 6*s+3*(last == 9)+2*(last == t)+(last == s)
    for i, name in enumerate(NAMES):
        w = noisy(load(name), .002, 1, 2099900+i)[0]
        p, q, tags = labels(w, x)
        np.testing.assert_equal(logits([w], torch.tensor(x)[None])[0].argmax(-1).numpy(), p)
        np.testing.assert_equal(s, q)
        np.testing.assert_equal(found, tags)
    print("Independent logits, labels, roles matched all", len(NAMES)*len(x))
    for j in range(2):
        t0, c = perf_counter(), process_time()
        hits = counts(w, 1 << 20, 2099998)
        print(hits, "wall", perf_counter()-t0, "CPU", process_time()-c)
