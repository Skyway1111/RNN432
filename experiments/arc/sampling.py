"""Direct fresh and common-random-number checks alongside ideal iid risk."""

from csv import DictReader
from functools import cache

import numpy as np

from . import accelerated
from .clocked import artifact, solver

REPLICATES = 4
COSTS = {"switch": "switch", "live": "rivals", "fast-lattice": "lattice", "double-lattice": "lattice2"}


def table(file):
    return DictReader(artifact(file + ".tsv").decode().splitlines(), delimiter="\t")


@cache
def prices():
    grid = {}
    for key, tag in COSTS.items():
        for r in table("matched"):
            if r["method"] == tag:
                grid[key, int(r["B"])] = {
                    "fresh": int(r["fresh_grant"]),
                    "plain": int(r["bank_grant"]),
                    "repeat": int(r["repeat_fresh_grant"]),
                    "high": int(r["fresh_high"]),
                }
        for r in table("strongest"):
            if r["method"] == tag:
                grid.setdefault((key, int(r["B"])), {"fresh": int(r["both_fresh"])}).update(
                    bank=int(r["both_bank"]), upper=int(r["bank_high"])
                )
        for r in table("reuse"):
            if r["method"] == tag and r["layout"] == "public" and r["A"] in ("1", "192"):
                grid[key, int(r["B"])]["reuse" + r["A"]] = int(r["fresh_grant"])
    for (phase, cap, key, regime), (_, fresh, plain, ordered) in accelerated.clocks().items():
        if phase == 0 and regime == "resident":
            for variant in (key, key + "-new"):
                grid[variant, cap] = {
                    "fresh": int(fresh),
                    "plain": int(plain),
                    "bank": int(max(plain, ordered)),
                }
    return grid


@cache
def counts():
    n = np.unique([i for g in prices().values() for i in g.values()])
    assert len(prices()) == 31 + 4 * len(accelerated.ALL) and all(n % 16 == 0) and n[0] > 0
    return n


def paths(w, uid, verify=False):
    n = counts()
    out = np.zeros((2, REPLICATES, len(w), len(n)), np.int32)
    scratch = np.empty((11, 512), np.float32) if verify else np.empty(0, np.float32)
    fn = solver()
    for i, seed in enumerate([uid, 10000]):
        for r in range(REPLICATES):
            key = np.random.PCG64([5350000, seed, r]).random_raw(32)
            if not key.reshape(4, 8).any(axis=0).all():
                raise ValueError("zero RNG state")
            for a, t in enumerate(w):
                state = key.copy()
                for j, size in enumerate(np.diff(n, prepend=0)):
                    test = verify and i == 0 and r == 0
                    if test:
                        check = state.copy()
                        bank = np.empty((11, size), np.float32)
                        for k in range(0, size, 512):
                            m = min(size - k, 512)
                            fn(3, t, scratch, m, check.ctypes.data)
                            bank[:, k : k + m] = scratch.ravel()[: 11 * m].reshape(11, m)
                        labels = np.argsort(-bank[:10], axis=0, kind="stable")[1]
                        np.testing.assert_array_equal(bank[10], labels)
                    hit = fn(5, t, scratch, size, state.ctypes.data)
                    if test:
                        np.testing.assert_array_equal(state, check)
                        assert hit == fn(0, t, bank, size, None)
                    out[i, r, a, j] = hit
    return out.cumsum(axis=-1, dtype=np.int32)


if __name__ == "__main__":
    from time import perf_counter

    from az import panel

    print(prices()["live", 115200000], len(counts()), counts()[-1], flush=True)
    w = panel.terminals()[:3]
    a = paths(w, 3000, True)
    tic = perf_counter()
    b = paths(w, 3001)
    np.testing.assert_array_equal(a[1], b[1])
    assert (a[0] != b[0]).any()
    print(a.shape, perf_counter() - tic, a[..., -1].mean((0, 1)) / counts()[-1])
