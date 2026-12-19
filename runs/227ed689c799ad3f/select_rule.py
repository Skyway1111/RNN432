"""One global assignment byte per doubling, chosen without any reference or hit counts."""

import sys
import time

import area
import numpy as np
from area import SEED
from grid import WIDTH

import data

GROUPS = ((0,), (1,), (2, 3), (4, 5, 6, 7))
DIRECTIONS = 64
COUNT = 256
PILOT = 2281600
OUT = data.TMP / "search"
OMITTED = (
    (220, 50, 1, 53),
    (106, 178, 19, 162),
    (171, 182, 1, 53),
    (88, 165, 214, 106),
    (106, 129, 1, 53),
    (106, 185, 14, 53),
)


def search(h, ws, count=COUNT):
    x = np.empty((count, *ws.shape[:-1]))
    costs = np.empty_like(x, dtype=np.int32)
    raw = np.zeros(ws.shape[:-1])
    t = time.perf_counter()
    for i in range(count):
        tab, wt = area.block([h], SEED + h * COUNT + i, raw=True)
        out, p, _ = area.solve(ws, tab, 2 * area.LEVEL, detailed=True)
        assert (out[..., 2] == WIDTH).all()
        x[i] = out[..., 0]
        costs[i] = out[..., 1]
        # Uncalibrated consensus. Undo the rank-only weights on each band.
        raw += p[..., :3].sum(-1) @ wt
    print(
        "development phase",
        h,
        "N",
        x.shape,
        "max charge",
        costs.max(),
        "unconstrained over 900k",
        int((costs > area.LEVEL).sum()),
        "seconds",
        round(time.perf_counter() - t, 2),
        data.digest(x),
        flush=True,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"phase{h}.npz", pred=x, cost=costs, raw=raw / count)


def loss(pred, target, n):
    var = target * (1 - target) / (n * area.LEVEL // 2880)
    e = (pred - target) ** 2
    ratio = e.mean(-1) / var.mean(-1)
    pooled = e.mean((1, 3)) / var.mean((0, 2))
    return 0.65 * pooled.mean(-1) + 0.15 * pooled.max(-1) + 0.20 * ratio.max((1, 2))


def choose(omit=-1):
    mask = np.arange(6) != omit
    f = [np.load(OUT / f"phase{h}.npz") for h in range(8)]
    target = np.mean([r["raw"][mask] for r in f], axis=0)
    blocks = [np.sum([f[h]["pred"][:, mask] for h in group], axis=0) for group in GROUPS]
    ok = np.stack(
        [
            np.max([f[h]["cost"][:, mask].max((1, 2, 3)) for h in group], axis=0) < 885_000
            for group in GROUPS
        ]
    )
    idx = []
    base = 0.0
    for j, p in enumerate(blocks):
        score = loss((base + p) / 2**j, target, 2**j)
        assert ok[j].any()
        best = int(np.argmin(np.where(ok[j], score, np.inf)))
        idx.append(best)
        base += p[best]

    # Coordinate descent keeps all smaller caps in the objective.
    def objectives(r):
        s = 0.0
        values = []
        for j, p in enumerate(blocks):
            s = s + (p if r == j else p[idx[j]])
            values.append(loss(np.atleast_1d(s).reshape(-1, *target.shape) / 2**j, target, 2**j))
        return np.stack(np.broadcast_arrays(*values))

    print("greedy", idx, "scores", objectives(None)[:, 0])
    for sweep in range(12):
        old = idx.copy()
        for j in (3, 2, 1, 0):
            a = objectives(j)
            value = a.mean(0) + 0.2 * a.max(0)
            idx[j] = int(np.argmin(np.where(ok[j], value, np.inf)))
        if idx == old:
            break
    print("allowed by work", ok.sum(1), "selected bytes", idx, "scores", objectives(None)[:, 0])
    np.savez(OUT / f"selected{omit}.npz", idx=idx, objective=objectives(None), allowed=ok)
    return idx


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "select":
        assert tuple(choose()) == area.INDEX
        values = tuple(tuple(choose(j)) for j in range(6))
        print("omitted", values)
        assert values == OMITTED
    else:
        smoke = action == "smoke"
        if smoke:
            OUT = data.TMP / "search_smoke"
        ws = data.models(3 if smoke else DIRECTIONS, PILOT)
        for h in range(8) if smoke else map(int, sys.argv[1:]):
            search(h, ws, 6 if smoke else COUNT)
        if smoke:
            choose()
