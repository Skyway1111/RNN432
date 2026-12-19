"""Independent FP64 references in halves, and matched sparse and common-input audits."""

from concurrent.futures import ThreadPoolExecutor
from time import process_time
import os, sys
import numpy as np
from center import CAPS, TMP
from cohorts import LEVELS, weights, save, read, OUT, digest
from rivals import speed, audit, gaussian

HALF = 2**20
PAIR = 2**16
ACTIVE = 8192


def stream(seed):
    return np.random.PCG64(seed).random_raw(32)


def hits(w, seed, n=HALF, block=8):
    state = stream(seed)
    assert w.dtype == float and w.flags.c_contiguous and n % 8 == 0
    h = speed(w.ctypes.data, None, n, state.ctypes.data, 0, block)
    assert 0 <= h <= n
    return h


def truth_at(g, b, w):
    row = np.empty((*w.shape[:-1], 2), "i")
    for s, j, h in np.ndindex(row.shape):
        row[s, j, h] = hits(w[s, j], [2432000 + g, b, s, j, h])
    return row


def truth(g, threads=2):
    start = process_time()
    w = weights(g)
    print("reference", g, w.shape, digest(w), "rows per half", HALF, flush=True)
    pieces = []
    with ThreadPoolExecutor(threads) as ex:
        for b in range(0, len(w), 16):
            group = list(ex.map(lambda i: truth_at(g, i, w[i]), range(b, b + 16)))
            part = np.array(group)
            pieces.append(part)
            path = OUT / f"partial{g}_{b}.npy"
            np.save(path, part)
            print(
                "reference",
                g,
                "completed",
                b + 16,
                "CPU",
                round(process_time() - start, 2),
                flush=True,
            )
    save(
        f"truth{g}",
        halves=np.stack(pieces).reshape(*w.shape[:-1], 2),
        half=np.array(HALF),
    )


def panels(w, x):
    assert (
        x.flags.c_contiguous
        and x.shape[0] == 10
        and x.dtype == float
        and x.shape[1] % 8 == 0
    )
    a = np.empty((4, x.shape[1]), "i")
    h = audit(w.ctypes.data, x.ctypes.data, len(x.T), a.ctypes.data)
    ok = a[0] == a[1]
    assert ok.sum() == h
    return ok, a


def common(g, w, b, rows=PAIR):
    rng = np.random.default_rng([2435100 + g, b])
    x = rng.standard_normal((10, rows))
    mask = np.stack([panels(a, x)[0] for a in w.reshape(-1, 432)]).reshape(
        *w.shape[:-1], rows
    )
    if g == 2:
        return np.count_nonzero(mask[2] ^ mask[3], axis=-1)
    dis = np.count_nonzero(mask[:, 1::2] ^ mask[:, ::2], axis=-1)
    radial = np.count_nonzero(mask[1] ^ mask[0], axis=-1)
    return np.stack([*dis, radial[::2], radial[1::2]])


def sparse(g, w, b, limits):
    summary = np.empty((*limits.shape, 3), int)
    for s, j in np.ndindex(w.shape[:-1]):
        x = np.random.default_rng([2435500 + g, b, s, j]).standard_normal((10, ACTIVE))
        ok, a = panels(w[s, j], x)
        # #1750/97e7344 family work, free draws and labels, plus an optimistic no-mask price.
        costs = a[3] + 144
        assert costs.min() >= 304 and costs.max() <= 2512
        spent = np.cumsum(costs) + 2048
        paid = limits[s, j]
        count = np.searchsorted(np.r_[2048, spent[:-1]] + 2512, paid, side="right")
        assert count.max() < ACTIVE and count.min() > 0
        summary[s, j, ..., 0] = count
        summary[s, j, ..., 1] = ok.cumsum()[count - 1]
        summary[s, j, ..., 2] = spent[count - 1]
        assert np.all(spent[count - 1] <= paid)
    return summary


def audit_all(g):
    w = weights(g)
    work = np.stack([read(f"f{g}_{n}")["work"] for n in LEVELS], 3)
    cap = np.broadcast_to(np.array(CAPS), work.shape[:-2])
    active = np.stack(
        [
            work[..., 0, 2],
            cap,
            work[..., 1, 2],
            work[..., 3, 2],
            work[..., 4, 2],
            work[..., 9, 2],
            work[..., 2, 0],
        ],
        -1,
    )
    pair = []
    cost = []
    for b, v in enumerate(w):
        pair.append(common(g, v, b))
        cost.append(sparse(g, v, b, active[b]))
        if (b + 1) % 48 == 0:
            print("pairs and active", g, b + 1, flush=True)
    save(
        f"paired{g}",
        xor=np.array(pair, "i"),
        rows=np.array(PAIR),
        stops=np.array(cost, "i"),
    )


def verify_class(a, x):
    ok, t = panels(a, x)
    z = np.zeros((x.shape[1], 16))
    for v in x:
        z = np.maximum(z @ a[16:272].reshape(16, 16).T + v[:, None] * a[:16], 0)
    p = (z @ a[272:].reshape(10, 16).T).argmax(1)
    y = np.argsort(x, axis=0)[-2]
    np.testing.assert_array_equal(t[:2], np.stack([p, y]))
    return ok.sum()


def quick():
    from explore import dev

    w = dev(1)
    rng = np.random.default_rng(2428500)
    x = rng.standard_normal((10, 16384))
    for v in w[:, 0, 0]:
        verify_class(v, x)
        state = stream([2428501])
        bank = np.empty((10, 1024))
        gaussian(state.ctypes.data, bank.ctypes.data, 1024)
        assert verify_class(v, bank) == hits(v, [2428501], 1024)
    start = process_time()
    for b, v in enumerate(w[:, 0, 0]):
        h = hits(v, [2428502, b])
        assert h == hits(v, [2428502, b], block=4)
    print(
        "K4/K8 exact pilot, numpy agreement, FP64 CPU ns/input",
        (process_time() - start) * 1e9 / (12 * HALF),
        flush=True,
    )
    a = w[:2].reshape(2, 2, 432)
    common(0, a, 2428503, rows=4096)
    sparse(0, a, 2428503, np.broadcast_to(np.array(CAPS) * 0.73, (2, 2, 4)))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "quick":
            quick()
        elif arg == "audit":
            for g in range(3):
                audit_all(g)
        else:
            truth(int(arg), int(os.environ.get("ORACLE_THREADS", 2)))
