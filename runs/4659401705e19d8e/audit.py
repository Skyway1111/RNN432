"""Check the gate forecast without executing the target's second suffix."""
import sys
from pathlib import Path

import numpy as np
import torch

from az.model import trace
from az.zoo import checkpoint
from probe import BLOCK, END, HERE, checks, forward, sample, score
from replay import draw


def blind(w, h, x, k):
    # A0, B0, B1 only. Reconstruct A1 up to and including the arrival from A0.
    seq = np.broadcast_to(h[:, :, [0, 1, 1], None], (*h.shape[:2], 3, 3, 10)).copy()
    seq[..., k] = x[..., [0, 0, 1]].swapaxes(1, 2)[:, None]
    z, pre, _ = trace(w, torch.from_numpy(seq.reshape(-1, 10)))
    u = pre.numpy().reshape(*seq.shape, 16)
    delta = (x[..., 1]-x[..., 0])[:, None, :, None]
    anchor = u[:, :, 0, :, k]
    change = np.maximum(anchor+delta*w.Wi, 0)-np.maximum(anchor, 0)
    for t in range(k+1, 10):
        lower, upper = np.moveaxis(u[:, :, 1:, :, t], 2, 0)
        du = upper-lower
        secant = np.divide(np.maximum(upper, 0)-np.maximum(lower, 0), du,
                           where=du != 0, out=(lower > 0).astype(float))
        change = (change @ w.Wh.T)*secant
    return z.numpy().reshape(*seq.shape)[:, :, 0]+change @ w.Wo.T


def check():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(5140003)
    print("CPU Torch", torch.__version__, "numpy", np.__version__, "audit root 5140003")
    n, err = 0, 0
    for maker in (sample, draw):
        case = maker(rng, BLOCK)
        checks(case)
        h, y, x, _ = case
        for s in range(5):
            w = checkpoint(s, END)
            perm = rng.permutation(16)
            g = 2.**rng.integers(-5, 6, 16)
            v = (w.Wi[perm]*g, w.Wh[perm][:, perm]*g[:, None]/g, w.Wo[:, perm]/g)
            a = score(w, case, True, audit=True)
            np.testing.assert_allclose(a, score(v, case, True), atol=1e-13)
            for k in range(4, 10):
                idx = np.where(y[:, 1] == k)[0]
                q = x[idx//2]
                _, preds = forward(w, h[idx], q, k, True)
                got = preds[1][:, :, 0]
                ref = blind(w, h[idx], q, k)
                np.testing.assert_allclose(got, ref, atol=1e-9, rtol=1e-12)
                np.testing.assert_array_equal(got.argmax(-1), ref.argmax(-1))
                n += ref.size//10
                err = max(err, abs(got-ref).max())
    print("State permutations and positive scaling passed, both samplers and all terminal seeds.")
    print(f"Blind three-corner check {n} score vectors, 0 winner differences, max logit error {err:.3g}")


def compare(tmp):
    for src in sorted(HERE.glob("*.npz")):
        with np.load(src) as a, np.load(Path(tmp)/src.name) as b:
            assert set(a) == set(b)
            exact = True
            for name in a:
                if np.issubdtype(a[name].dtype, np.number):
                    np.testing.assert_allclose(a[name], b[name], atol=2e-13, rtol=1e-12)
                else:
                    np.testing.assert_array_equal(a[name], b[name])
                exact &= np.array_equal(a[name], b[name])
        print(src.name, "reproduced, exact array equality", exact)


if __name__ == "__main__":
    compare(sys.argv[1]) if len(sys.argv) > 1 else check()
