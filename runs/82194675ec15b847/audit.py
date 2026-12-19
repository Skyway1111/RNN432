"""Independent posterior and conditional-choice audit. Execute from the repository root."""
import hashlib
import io
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
A = "144c9320f1f5ffa892745c7d0361045589662024:runs/a0f121497e34cbd7/"
B = "e446af8670b16cb9cb44cd9d18c63e25e04e9b46:runs/2231b09a2ca17ca1/"
DRAWS = 131072
PAIRS = 32768
HILO = 32768
RANGE = range(2, 10)
DIRECT = "accuracy ties total late last rank rank_late fix8 fix8_late fix9 fix9_last"
REFERENCES = "true true_late marginal_hit marginal marginal_late oracle8_hit oracle8_late oracle9_hit oracle9_last"
TWIN = "V X G C reverse other C4 switch both four opposite ideal ties"
COND = "mass high low joint wrongH wrongL reverse bothH bothL quartet ties"


def archive(name):
    data = subprocess.check_output(["git", "show", name])
    print(name, "sha256", hashlib.sha256(data).hexdigest())
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        return dict(f)


def cohort(group):
    if group == "A":
        z = archive(A+"ordinary.npz")
        assert z["steps"][-1] == 1048576
        ids = np.arange(192) + 2160000
        np.testing.assert_array_equal(z["init"], ids)
        with np.load("data/terminals.npz") as mirror:
            np.testing.assert_array_equal(z["W"], mirror["W"])
        weights = np.stack([z["earlier"][:, list(z["steps"]).index(16384)], z["W"]], 1)
    else:
        assert group == "B"
        f, g = archive(B+"prefix.npz"), archive(B+"late_end.npz")
        ids = np.arange(128) + 2322000
        early = f["state"][:, :, 0]
        late = g["w"][:128, list(g["arms"]).index("N")]
        assert (g["steps"][0], g["steps"][-1]) == (65536, 1048576)
        np.testing.assert_array_equal(early[:, list(f["ages"]).index(65536)], late[:, 0])
        weights = np.stack([early[:, list(f["ages"]).index(16384)], late[:, -1]], 1)
    assert weights.shape == (len(ids), 2, 432) and np.isfinite(weights).all()
    print(group, "paired fp32 SHA256", hashlib.sha256(weights.tobytes()).hexdigest())
    return ids, weights.astype(float)


def predict(ws, x):
    """Two checkpoints, one panel. Full scores retained only for exact tie checks."""
    shape = x.shape[:-1]
    seq = x.reshape(-1, 10)
    models, ties = [], []
    for w in ws:
        a, r, o = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
        h = np.maximum(seq[:, :1]*a, 0)
        drive = np.empty_like(h)
        for v in seq.T[1:]:
            h = h @ r.T
            np.multiply(v[:, None], a, out=drive)
            h += drive
            np.maximum(h, 0, out=h)
        score = h @ o.T
        choice = score.argmax(1)
        maximum = score[np.arange(len(seq)), choice]
        assert np.isfinite(maximum).all()
        models.append(choice.reshape(shape))
        ties.append(((score == maximum[:, None]).sum(1) > 1).reshape(shape))
    return np.stack(models), np.stack(ties)


def leaders(u, k):
    a, b = np.argpartition(-u[:, :k], 1, axis=1)[:, :2].T
    rows = np.arange(len(u))
    m, s = u[rows, a], u[rows, b]
    assert np.all(m > s)
    left = 10-k
    h = left*(1-m)*m**(left-1) if left else np.zeros(len(u))
    return a, b, h, s**left


def sign(c, a, b):
    return (c == a).astype(np.int8) - (c == b)


def innovation(before, after):
    """Posterior of the two old leaders after one arrival minus its prior."""
    a, b, h, l = before
    i, j, v, w = after
    return sign(i, a, b)*v + sign(j, a, b)*w - (h-l)


def ordinary(ws, n, seed):
    x = np.random.default_rng(seed).normal(size=(n, 10))
    u = ndtr(x)
    c, tie = predict(ws, x)
    ranking = (-x).argsort(1)
    y = ranking[:, 1]
    rows = np.arange(n)
    marginal = ((1-u)*u**8).argmax(1)
    fixed, oracle = {}, {}
    out = np.zeros((2, 8))
    weights = np.zeros_like(x)
    before = leaders(u, 2)
    for k in RANGE:
        a, b, h, l = before
        if k in (8, 9):
            policy = np.where(h >= l, a, b)
            fixed[k] = np.where(c < k, policy, c)
            oracle[k] = np.where(y < k, policy, y)
        after = leaders(u, k+1)
        v = innovation(before, after)/2
        out[:, k-2] = (v*sign(c, a, b)).mean(1)
        weights[rows, a] += v
        weights[rows, b] -= v
        if k == 7:
            early = weights.copy()
        if k == 8:
            first8 = weights.copy()
        before = after
    np.testing.assert_array_equal(before[1], y)
    late, last = weights-early, weights-first8
    rank = (x[None, :, :] > x[rows, c][:, :, None]).sum(2)
    freq = np.stack([np.bincount(z, minlength=10)/n for z in rank])
    np.testing.assert_array_equal(freq[:, 1], (c == y).mean(1))

    def value(w, choices):
        return w[rows, choices].mean(axis=-1)

    def independent_ranks(w):
        return freq @ np.take_along_axis(w, ranking, axis=1).mean(0)

    direct = np.stack([(c == y).mean(1), tie.sum(1), value(weights, c),
                       value(late, c), value(last, c), independent_ranks(weights),
                       independent_ranks(late), (fixed[8] == y).mean(1), value(late, fixed[8]),
                       (fixed[9] == y).mean(1), value(last, fixed[9])], 1)
    np.testing.assert_allclose(out.sum(1), direct[:, 2], atol=1e-13)
    ref = np.array([value(weights, y), value(late, y), (marginal == y).mean(),
                    value(weights, marginal), value(late, marginal),
                    (oracle[8] == y).mean(), value(late, oracle[8]),
                    (oracle[9] == y).mean(), value(last, oracle[9])])
    return dict(direct=direct, steps=out, ranks=freq, ref=ref)


def swap(x, a, b):
    z = x.copy()
    rows = np.arange(len(x))
    z[rows, a], z[rows, b] = x[rows, b], x[rows, a]
    return z


def twins(ws, n, seed):
    """Pair continuations with one redraw and with all suffix positions redrawn."""
    x, alt = np.random.default_rng(seed).normal(size=(2, n, 10))
    u = ndtr(x)
    new = ndtr(alt)
    base, btie = predict(ws, x)
    y = leaders(u, 10)[1]
    ans = np.empty((2, 2, 8, len(TWIN.split())))
    before = leaders(u, 2)
    for k in RANGE:
        a, b, _, _ = before
        after = leaders(u, k+1)
        replaced = u[:, :k+1].copy()
        replaced[:, k] = new[:, k]
        contrast = (innovation(before, after)-innovation(before, leaders(replaced, k+1)))/4
        single = x.copy()
        single[:, k] = alt[:, k]
        multi = single.copy()
        multi[:, k+1:] = alt[:, k+1:]
        opposite = swap(x, a, b)
        base_swapped, bstie = predict(ws, opposite)
        q, target = sign(base, a, b), sign(y, a, b)
        strict = (base == y) & ~btie & (sign(base_swapped, a, b) == -target) & ~bstie
        for z, panel in enumerate((single, multi)):
            if k == 9 and z:
                ans[:, z, -1] = ans[:, 0, -1]
                break
            y2 = np.argpartition(-panel, 1, axis=1)[:, 1]
            outputs, ties = predict(ws, np.stack([panel, swap(panel, a, b)]))
            c, cs = outputs[:, 0], outputs[:, 1]
            q2, target2 = sign(c, a, b), sign(y2, a, b)
            switch = q*q2 == -1
            gate = (q != q2) & ~switch
            both = switch & (base == y) & (c == y2)
            reverse = switch & (base == y2) & (c == y)
            other = switch & ~(both | reverse)
            four = both & strict & (sign(cs, a, b) == -target2) & ~ties.any(1)
            needed = target*target2 == -1
            assert not np.any((both | reverse) & ~needed)
            value = contrast*(q-q2)
            ideal = np.mean(contrast*(target-target2))
            parts = [(value*mask).mean(1) for mask in (switch, gate, both, reverse, other, four)]
            counts = [mask.mean(1) for mask in (switch, both, four)]
            ans[:, z, k-2] = np.stack([value.mean(1), *parts, *counts, np.repeat(needed.mean(), 2),
                                       np.repeat(ideal, 2), ties.sum((1, 2))+btie.sum(1)+bstie.sum(1)], 1)
        before = after
    np.testing.assert_allclose(ans[..., 0], ans[..., 1]+ans[..., 2], atol=1e-13)
    np.testing.assert_allclose(ans[..., 1], ans[..., 3:6].sum(-1), atol=1e-13)
    return ans


def conditional(ws, n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 10))
    a, b, h, l = leaders(ndtr(x), 9)
    high, low = x.copy(), x.copy()
    high[:, -1] = -ndtri(h*rng.random(n))
    low[:, -1] = ndtri(l*rng.random(n))
    assert np.all(high[:, -1] > x[np.arange(n), a])
    assert np.all(low[:, -1] < x[np.arange(n), b])
    c, ties = predict(ws, np.stack([high, low, swap(high, a, b), swap(low, a, b)]))
    ha, lb = c[:, 0] == a, c[:, 1] == b
    hb, la = c[:, 0] == b, c[:, 1] == a
    both_h, both_l = ha & (c[:, 2] == b), lb & (c[:, 3] == a)
    w = 2*h*l
    metrics = [ha, lb, ha & lb, hb, la, hb & la, both_h, both_l, both_h & both_l & ~ties.any(1)]
    return np.stack([np.repeat(w.mean(), 2), *[(z*w).mean(1) for z in metrics], ties.sum((1, 2))], 1)


def measure(ws, idx):
    return dict(**ordinary(ws, DRAWS, 5120100+idx),
                twin=twins(ws, PAIRS, 5122100+idx), cond=conditional(ws, HILO, 5124100+idx))


def save(name, data):
    for key, value in data.items():
        assert np.isfinite(value).all(), key
    path = HERE/(name+".npz")
    if path.exists():
        with np.load(path) as prev:
            assert sorted(prev.files) == sorted(data)
            for key in data:
                np.testing.assert_allclose(data[key], prev[key], rtol=1e-12, atol=1e-13, err_msg=key)
        print("verified", path.name)
    else:
        np.savez_compressed(path, **data)
    print(path.name, path.stat().st_size, "sha256", hashlib.sha256(path.read_bytes()).hexdigest())


def execute(group, fn, name):
    ids, weights = cohort(group)
    start = time.process_time()
    rows = []
    for i, w in enumerate(weights):
        rows.append(fn(w, i + 1000*(group == "B")))
        if (i+1) % 16 == 0:
            print(name, group, i+1, "CPU", round(time.process_time()-start, 2),
                  "RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
    save(name+group, dict(ids=ids, **{k: np.stack([r[k] for r in rows]) for k in rows[0]}))


if __name__ == "__main__":
    execute(sys.argv[1], measure, "main")
