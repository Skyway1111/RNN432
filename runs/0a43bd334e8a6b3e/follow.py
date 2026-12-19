"""New blind perturbations and an earlier learner cohort. No changes to the primary test."""

from functools import cache
import sys
from time import process_time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from cohorts import LEVELS, SCALES, checkpoints, read, digest, save, OUT
import center, forecast, partition, reference, rivals, study
from center import TMP


def models(g):
    if g == 2:
        with np.load(TMP / "prefix.npz") as z:
            assert z["steps"][-1] == 65536 and z["arms"][0] == "N"
            base = z["w"][192:, 0].astype(float)
            assert base.shape == (320, 432)
    else:
        base = checkpoints()[:, g]
    j = 6 if g == 2 else 8
    e = np.array(
        [
            np.random.default_rng([2430100 + g, b]).standard_normal((j, 432))
            for b in range(len(base))
        ]
    )
    return np.ascontiguousarray(
        base[:, None, None] + SCALES[None, :, None, None] * e[:, None]
    )


@cache
def qmc(n):
    x, count = study.qmc_points(n)
    end = (count + 15) // 16 * 16
    y = np.zeros((10, end), "f")
    y[:, :count] = x[:, :count]
    # All-zero padding gives class 0 and true runner-up 1 in the SIMD comparator.
    return y, count


def classify(w, n):
    x, count = qmc(n)
    ws = w.reshape(-1, 432).astype("f")
    result = np.array(
        [rivals.speed(z.ctypes.data, x.ctypes.data, x.shape[1], None, 1, 8) for z in ws]
    )
    assert result.min() >= 0 and result.max() <= count
    return result.reshape(w.shape[:-1]) / count


def local(w, n):
    t, p = center.layout(n)
    z, detail, _ = center.compute(w, t, 120000000, True, blocks=p)
    assert z[..., 2].min() == len(t)
    target = detail[..., :3].sum(-1).reshape(-1, len(t))
    output = []
    for key in partition.TYPES:
        tab, count, _ = partition.layout(n, key)
        mean, codes, _ = partition.evaluate(w, tab, count, True)
        raw = partition.signals(codes, count, len(t))
        cursor = 0
        masses = []
        for k, m in zip(partition.structure(n)[1], count):
            cursor += 2 + 16 * k
            end = cursor + m * (12 - k) * 16
            x = tab[cursor:end].reshape(m, 12 - k, 16)
            a = np.zeros((16, count.max()))
            a[:, :m] = x[:, -1].T
            masses.append(a)
            cursor = end
        assert cursor == len(tab)
        wt = np.vstack(masses)[: len(t)]
        ys = np.einsum("ijk,ij->ki", raw, wt)
        np.testing.assert_allclose(ys.sum(1), mean.ravel(), atol=1e-6)
        wt = t[:, -1] / t[:, -1].sum()
        err = ys / wt - target
        output.append(np.stack([(err**2).mean(1), (err**2) @ wt, (err @ wt) ** 2], -1))
    return np.stack(output, 1).reshape(*w.shape[:-1], len(output), 3)


def estimate(w, n):
    y = []
    active = []
    for key in partition.TYPES:
        tab, count, paid = partition.layout(n, key)
        z = np.empty(w.shape[:-1], "i")
        a = partition.evaluate(w, tab, count, True, z)[0]
        np.testing.assert_array_equal(a, partition.evaluate(w, tab, count)[0])
        y.append(a)
        active.append(paid - z)
    t, p = center.layout(n)
    alt = center.compute(w, t, 900000 * n, name="release", blocks=p)[0]
    old = forecast.predictions(w, n, core=True)
    np.testing.assert_array_equal(alt[..., 0], old["pred"][..., 0])
    np.testing.assert_array_equal(alt[..., 1], old["work"][..., 0, 0])
    np.testing.assert_array_equal(len(t) - alt[..., 2], old["work"][..., 0, 3])
    scores = np.concatenate(
        (np.stack(y, -1), old["pred"][..., :5], classify(w, n)[..., None]), -1
    )
    conditional = np.concatenate(
        [
            local(np.ascontiguousarray(part[:, :, :2]), n)
            for part in np.array_split(w, max(1, len(w) // 8))
        ]
    )
    assert np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1
    return dict(
        y=scores,
        spent=np.array(paid),
        active=np.stack(active, -1),
        previous=old["work"][..., :5, :],
        local=conditional,
        qmc=np.array(qmc(n)[1]),
    )


def lock(g, quick=False):
    from explore import dev

    w = dev(2)[:2] if quick else models(g)
    print("follow-up", g, w.shape, digest(w), flush=True)
    for n in LEVELS:
        start = process_time()
        out = estimate(w, n)
        if not quick:
            save(f"new{g}_{n}", **out)
        print(
            "cap",
            900000 * n,
            "price",
            out["spent"],
            "active",
            out["active"].mean(),
            "cpu",
            round(process_time() - start, 2),
            flush=True,
        )


HALF = 2**19


def truth(g, quick=False, resume=False):
    w = models(g)
    k = 2 if quick else len(w)
    start = process_time()
    output = np.zeros((k, *w.shape[1:-1], 2), "i")

    def one(b):
        for s, j, h in np.ndindex(output[b].shape):
            output[b, s, j, h] = reference.hits(
                w[b, s, j], [2433000 + g, b, s, j, h], HALF
            )

    with ThreadPoolExecutor(2) as pool:
        for b in range(0, k, 16):
            path = OUT / f"newtruth{g}_{b}.npy"
            if resume and path.exists():
                output[b : b + 16] = np.load(path)
            else:
                list(pool.map(one, range(b, min(b + 16, k))))
                if not quick:
                    with path.with_suffix(".tmp").open("wb") as file:
                        np.save(file, output[b : b + 16])
                    path.with_suffix(".tmp").replace(path)
            print(
                "truth",
                g,
                "through",
                min(b + 16, k),
                "cpu",
                round(process_time() - start, 2),
                flush=True,
            )
    if not quick:
        save(f"newtruth{g}", halves=output, half=np.array(HALF))


def active(g):
    w = models(g)
    caps = np.broadcast_to(center.CAPS, (*w.shape[:-1], 4))
    r = [read(f"new{g}_{n}") for n in LEVELS]
    active = np.stack([q["active"][..., 0] for q in r], -1)
    live = np.stack([q["previous"][..., 0, 2] for q in r], -1)
    budget = np.stack((active, caps, live), -1)
    out = np.stack(
        [reference.sparse(g + 100, u, b, budget[b]) for b, u in enumerate(w)]
    )
    save(f"newactive{g}", stops=out.astype("i"))


def replay(g):
    w = models(g)
    for n in LEVELS:
        r = read(f"new{g}_{n}")
        for j, key in enumerate(partition.TYPES):
            t, c, price = partition.layout(n, key)
            skip = np.empty(w.shape[:-1], "i")
            y = partition.evaluate(w, t, c, True, skip)[0]
            np.testing.assert_array_equal(y, r["y"][..., j])
            np.testing.assert_array_equal(price - skip, r["active"][..., j])
        np.testing.assert_array_equal(classify(w, n), r["y"][..., -1])
        print("replayed all partitions, lattice and active charges", g, n, flush=True)
    expected = read(f"newtruth{g}")["halves"]
    for b in (0, len(w) // 2, len(w) - 1):
        s, j, h = b % 2, b % w.shape[2], int(b > 0)
        v = w[b, s, j]
        state = reference.stream([2433000 + g, b, s, j, h])
        x = np.empty((32, 10, 1024))
        hits = 0
        for _ in range(HALF // 32768):
            for chunk in x:
                rivals.gaussian(state.ctypes.data, chunk.ctypes.data, 1024)
            hits += reference.verify_class(
                v, x.transpose(1, 0, 2).copy().reshape(10, -1)
            )
        assert hits == expected[b, s, j, h]
    print("new reference NumPy halves", g, 3, "exact", flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a == "quick":
            lock(0, True)
        elif a == "pilot":
            truth(0, True)
        elif a.startswith("truth"):
            truth(int(a[-1]))
        elif a.startswith("resume"):
            truth(int(a[-1]), resume=True)
        elif a == "active":
            for g in range(3):
                active(g)
        elif a == "replay":
            for g in range(3):
                replay(g)
        else:
            lock(int(a))
