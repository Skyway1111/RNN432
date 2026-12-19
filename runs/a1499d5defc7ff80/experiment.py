"""Paired competing-gap experiment. Run with --check before the six base indices."""
import hashlib
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import betaincinv, ndtr, ndtri

from az.estimators import lattice, race, race_local
from az.model import DATA, NAMES, SAMPLE_OPS, logits, load, noisy

HERE = Path(__file__).resolve().parent
SIGMAS, COPIES = (.002, .004), 48
MODES = ("mean", "secant", "frozen")
DESIGNS, REPS = ("original", "relabel", "law"), (1, 16, 8)
BUDGETS = (1_620_000, 2_160_000, 4_320_000)
IID = 434471
N = 2**19
EDGES = np.array(race.EDGES)
SURVIVAL = np.exp(-3 * EDGES)
WIDTHS = -np.diff(SURVIVAL, append=0)
STRATA = np.array([8, 16, 24, 16])
START = np.cumsum(STRATA) - STRATA
PREFIX = [np.flatnonzero(np.arange(720) % 8 < n) for n in range(1, 9)]
GROUPS = ("all", "lower", "upper", "tieWin", "win04", "win15", "win50", "lost50", "switch", "steady")
FIELDS = ("weight", "ref", "refVar", "mean", "sec", "frozen", "meanBias", "secBias", "frozBias",
          "delta2", "alignment", "inspect", "skip", "twiceCov", "inspectBias", "skipBias", "unlocked")
NOISE, PERM, LATIN, GAP, TRUTH, RECHECK, BOOT = 900731, 819011, 882049, 902123, 490221, 551021, 734301


def digest():
    h = hashlib.sha256()
    for path in (HERE / "experiment.py", HERE / "report.py", DATA / "models.npz"):
        h.update(path.read_bytes())
    return h.hexdigest()


def position(f, order):
    return f._replace(x=f.x[:, np.argsort(order)], pair=order[f.pair], other=order[f.other])


def law(rng):
    """Randomized Latin strata within each (side, pair), one row per remaining top slot."""
    f = race_local.faces(8)
    a, b = f.pair[:, ::8]
    free = np.arange(8)[None, :]
    free = free + (free >= a[:, None]) + (free >= b[:, None] - 1)
    other = np.take_along_axis(free, rng.random(free.shape).argsort(1), axis=1).ravel()
    slots = np.arange(10)
    valid = (slots != f.pair[0, :, None]) & (slots != f.pair[1, :, None]) & (slots != other[:, None])
    low = np.nonzero(valid)[1].reshape(-1, 7)
    rank = rng.random((90, 8, 9)).argsort(1)
    u = (rank.reshape(-1, 9) + rng.random((720, 9))) / 8
    cdf = betaincinv(8, 3, u[:, 0])
    tail = 1 - cdf
    top = tail * np.where(f.upper, np.sqrt(u[:, 1]), u[:, 1])
    second = np.where(f.upper, top, tail)
    row = np.arange(720)
    x = np.empty_like(f.x)
    x[row, f.pair] = -ndtri(second)
    x[row, other] = -ndtri(np.where(f.upper, tail, top))
    x[row[:, None], low] = ndtri(u[:, 2:] * cdf[:, None])
    moves = race.increments(np.stack([top, second], axis=1))
    return race.Faces(x, f.pair, other, f.upper, (2 - f.upper) / 1080, moves)


def designs(i, d):
    f = race_local.faces(8)
    if d == 0:
        yield f
    elif d == 1:
        rng = np.random.default_rng([PERM, i])
        for _ in range(REPS[1]):
            yield position(f, rng.permutation(10))
    else:
        rng = np.random.default_rng([LATIN, i])
        for _ in range(REPS[2]):
            yield law(rng)


def prefix(f, n):
    r = PREFIX[n-1]
    return race.Faces(f.x[r], f.pair[:, r], f.other[r], f.upper[r], f.mass[r] / f.mass[r].sum(), f.move[r])


def classify(w, x):
    """Float64 CPU, chunk size chosen on a clean model before evaluation."""
    result = []
    for start in range(0, len(x), 8192):
        a = x[start:start+8192]
        h = np.maximum(0, a[:, :1] * w.Wi)
        for t in range(1, 10):
            z = h @ w.Wh.T
            z += a[:, t:t+1] * w.Wi
            h = np.maximum(z, 0, out=z)
        result.append((h @ w.Wo.T).argmax(1))
    return np.concatenate(result)


def accuracy(w, i, s):
    rng = np.random.default_rng([TRUTH, i, s])
    hits = np.zeros(2, dtype=int)
    for j in range(N // 8192):
        x = rng.standard_normal((8192, 10))
        y = x.argpartition(8, axis=1)[:, 8]
        hits[2*j*8192//N] += np.count_nonzero(classify(w, x) == y)
    return hits


def oriented(f):
    s, ids = np.indices(f.pair.shape).reshape(2, -1)
    q = f.pair[s, ids]
    p = np.where(f.upper[ids], f.pair[1-s, ids], f.other[ids])
    return ids, p, q


def gap_reference(w, f, rng):
    """Two independent randomized stratified integrals per row, split at the model's knots."""
    ids, p, q = oriented(f)
    row = np.arange(len(ids))
    k = np.repeat(np.arange(4), STRATA)
    v = (np.arange(len(k)) - START[k] + rng.random((len(ids), 2, len(k)))) / STRATA[k]
    decay = np.cbrt(SURVIVAL[k] - WIDTHS[k] * v).reshape(len(ids), -1)
    x = np.repeat(f.x[ids, None, :], decay.shape[1], axis=1)
    for col, multiplier in ((p, decay**2), (q, decay)):
        x[row, :, col] = -ndtri(ndtr(-f.x[ids, col, None]) * multiplier)
    pred = classify(w, x.reshape(-1, 10)).reshape(v.shape)
    hits = np.add.reduceat(pred == q[:, None, None], START, axis=2, dtype=int)
    return hits * (WIDTHS / STRATA)


def pairprod(x):
    return x[:, 0] * x[:, 1]


def diagnose(w, f, pred, chunks):
    """Replay secant directly at every shifted knot. Separate visited and skipped mass."""
    ids, p, q = oriented(f)
    row = np.arange(len(ids))
    x = np.tile(f.x[ids], (4, 1, 1))
    x[1:, row, p] += f.move[ids, :, 0].cumsum(1).T
    x[1:, row, q] += f.move[ids, :, 1].cumsum(1).T
    pre, out = race.anchor(w, f._replace(x=x.reshape(-1, 10)))
    out = out.reshape(4, -1, 10)
    margins = out[:, row, q, None] - out
    wins = out.argmax(2) == q
    stop = np.where(wins.any(0), wins.argmax(0), 3)
    seen = np.arange(3)[:, None] < stop
    post = SURVIVAL[stop] * wins.any(0)
    amounts = np.array([SURVIVAL[j] * race.interval(margins[j], margins[j+1]-margins[j], h, h, q)
                        for j, h in enumerate(np.diff(EDGES))])
    direct = (amounts * seen).sum(0) + post
    unlocked = amounts.sum(0) + SURVIVAL[-1] * wins[-1]
    pre = pre.reshape(10, 4, -1, 16)
    crosses = (pre[:, :-1] * pre[:, 1:] < 0).any((0, 3))
    changed = (crosses & seen).any(0)
    mean, sec, frozen = pred.reshape(3, -1)
    np.testing.assert_allclose(sec, direct, atol=1e-9, rtol=0)
    for values in (mean, frozen):
        np.testing.assert_allclose(values[~changed], sec[~changed], atol=1e-9, rtol=0)

    ref = chunks.sum(2)
    skip = post[:, None] - (chunks * (np.arange(4) >= stop[:, None])[:, None, :]).sum(2)
    a, b, c = pred.reshape(3, -1, 1) - ref
    inspect = b - skip
    delta = mean - sec
    stats = np.stack([np.ones(len(q)), ref.mean(1), ((ref[:, 0]-ref[:, 1])/2)**2,
                      *map(pairprod, (a, b, c)), a.mean(1), b.mean(1), c.mean(1),
                      delta**2, -b.mean(1)*delta, pairprod(inspect), pairprod(skip),
                      (inspect * skip[:, ::-1]).sum(1), inspect.mean(1), skip.mean(1),
                      pairprod(unlocked[:, None]-ref)], axis=1)
    upper = f.upper[ids]
    group = np.stack([np.ones_like(upper), ~upper, upper, wins[0], stop == 1, stop == 2,
                      (stop == 3) & wins[-1], ~wins.any(0), changed, ~changed])
    return (group * (f.mass[ids]/2)) @ stats


def evaluate(w, i, s):
    # Keep costs and estimates by replication. Wall time includes a separate setup measurement.
    out = np.empty((sum(REPS), 3, 8, 2))
    wall = np.zeros((3, 3, 8))
    setup = np.zeros(3)
    first = []
    j = 0
    cpu = [time.process_time()]
    for d, count in enumerate(REPS):
        t = time.perf_counter()
        layouts = list(designs(i, d))
        setup[d] = (time.perf_counter()-t)/count
        for r, full in enumerate(layouts):
            for n in range(1, 9):
                f = prefix(full, n)
                extra = (0, 100 + 13*len(f.x), 1200*len(f.x))[d]
                keep = []
                for m, mode in enumerate(MODES):
                    t = time.perf_counter()
                    pr, cost = race_local.predict(w, f, mode)
                    out[j, m, n-1] = pr.mean(0) @ f.mass, cost+extra
                    wall[d, m, n-1] += (time.perf_counter()-t)/count
                    if r == 0 and n == 8:
                        keep.append(pr)
                if keep:
                    first.append((f, np.stack(keep)))
            j += 1
    cpu.append(time.process_time())
    rng = np.random.default_rng([IID, i, s])
    lat, iid, lattice_wall, iid_wall = np.empty((4, len(BUDGETS)))
    for a, budget in enumerate(BUDGETS):
        t = time.perf_counter()
        lat[a], ops = lattice.estimate(w, budget)
        lattice_wall[a] = time.perf_counter()-t
        assert ops == budget
        t = time.perf_counter()
        x = rng.standard_normal((budget//SAMPLE_OPS, 10))
        iid[a] = np.mean(classify(w, x) == x.argpartition(8, axis=1)[:, 8])
        iid_wall[a] = time.perf_counter()-t
    cpu.append(time.process_time())

    anchors = []
    for d, (f, pred) in enumerate(first):
        chunks = gap_reference(w, f, np.random.default_rng([GAP, i, d]))
        anchors.append((f.mass[oriented(f)[0]] / 2) @ chunks.sum(2))
    stats = diagnose(w, f, pred, chunks)
    rerun = np.full_like(stats[0], np.nan)
    if i % COPIES < 4:
        second = gap_reference(w, f, np.random.default_rng([RECHECK, i]))
        again = np.stack([race_local.predict(w, f, mode)[0] for mode in MODES])
        np.testing.assert_array_equal(pred, again)
        rerun = diagnose(w, f, again, second)[0]
    cpu.append(time.process_time())
    hits = accuracy(w, i, s)
    cpu.append(time.process_time())
    return dict(out=out, lat=lat, iid=iid, wall=wall, setup=setup, lattice_wall=lattice_wall, iid_wall=iid_wall,
                anchors=anchors, stats=stats, rerun=rerun, hits=hits, cpu=np.diff(cpu))


def check():
    # Development data only.
    w = load("example")
    for n in range(1, 9):
        for x, y in zip(prefix(race_local.faces(8), n), race_local.faces(n)):
            np.testing.assert_allclose(x, y, rtol=1e-13, atol=1e-15)
    for d in range(3):
        f = next(designs(777, d))
        np.testing.assert_allclose(f.mass[f.upper].sum(), 1/3)
        ids, p, q = oriented(f)
        if d == 2:
            families = np.stack([p, q, np.where(f.upper[ids], f.other[ids], f.pair.sum(0)[ids]-q)], 1)
            for side in (False, True):
                assert len(np.unique(families[f.upper[ids] == side], axis=0)) == 720
        x = f.x[ids].copy()
        row = np.arange(len(x))
        for col, shift in ((p, 2), (q, 1)):
            x[row, col] = -ndtri(ndtr(-x[row, col])*np.exp(-shift*.01))
        np.testing.assert_array_equal(x.argsort(1)[:, -2], q)
        np.testing.assert_array_equal(classify(w, x), logits([w], torch.tensor(x[None])).argmax(2)[0].numpy())
    sample = evaluate(w, 0x420, 0)
    assert np.all(np.isfinite(sample["stats"]))
    assert np.all((sample["out"][..., 0] >= 0) & (sample["out"][..., 0] <= 1))
    assert np.isfinite(sample["rerun"]).all()
    print("PASS prefix, mass, families, order, float64 CPU vs torch, secant replay, steady gates, rerun, costs")
    print("Clean development example CPU seconds by section", sample["cpu"], "total", time.process_time(),
          "peak KiB", resource.getrusage(0).ru_maxrss)


def run(base):
    name = NAMES[base]
    ws = [noisy(load(name), sigma, COPIES, NOISE+base) for sigma in SIGMAS]
    start = time.perf_counter()
    race_local.faces(8)
    t = time.perf_counter()
    for b in BUDGETS:
        lattice.estimate(ws[0][0], b)
    lattice_cold = time.perf_counter() - t
    rows = []
    for j in range(COPIES):
        for s in range(2):
            rows.append(evaluate(ws[s][j], base*COPIES+j, s))
        if (j+1) % 8 == 0:
            print(name, j+1, "pairs, CPU s", round(time.process_time(), 3), "wall s",
                  round(time.perf_counter()-start, 3), "peak KiB", resource.getrusage(0).ru_maxrss, flush=True)
    data = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    np.savez_compressed(HERE / (name+".npz"), **data, digest=digest(), cold=[t-start, lattice_cold],
                        total=[time.process_time(), time.perf_counter()-start, resource.getrusage(0).ru_maxrss])


if __name__ == "__main__":
    assert torch.get_num_threads() <= 2 and not torch.cuda.is_available()
    if sys.argv[1] == "--check":
        check()
    else:
        run(int(sys.argv[1]))
