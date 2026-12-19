"""Freeze numeric forecasts before drawing independent inputs. All seeds use NumPy PCG64."""
import hashlib
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np

from az.estimators import lattice, race_local
from az.model import NAMES, SAMPLE_OPS, load, noisy
from az.zoo import checkpoint
from eliminate import LAYOUT, LEVEL, MODES, estimate, integrate, rule, solve
from iid import labels, reference, sparse_ops

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/".cache"
CACHE.mkdir(exist_ok=True)
LEVELS = np.arange(1, 9)
PRIMARY = (1, 2, 4, 8)
METHODS = (*MODES, "secant", "lattice", "raw")
DRAW = {"low": 128, "high": 96}
AGES = (24, 25, 26, 27, 29)
LAYOUTS = tuple(range(2098400, 2098408))


def veto(w):
    pressure = w.Wi*(w.Wo[:-1].mean(0)-w.Wo[-1])
    return int(np.argmax(np.where(w.Wi > 0, pressure, -np.inf)))


def edited(w, row):
    r = veto(w)
    out = w.Wo.copy()
    out[row, r] += w.Wo[:-1, r].mean()-w.Wo[-1, r]
    return w._replace(Wo=out)


def suite():
    for name in NAMES:
        yield "clean", name, -1, 24, load(name)
    for group, sigma, seed in (("low", .002, 2080000), ("high", .004, 2080100)):
        for j, name in enumerate(NAMES):
            for k, w in enumerate(noisy(load(name), sigma, DRAW[group], seed+j)):
                yield group, name, k, 22, w
    for stage, age in enumerate(AGES):
        for j in range(5):
            w = checkpoint(j, 2**age)
            ws = [w, *noisy(w, .002, 8, 2086000+5*stage+j)]
            for k, v in enumerate(ws):
                yield f"age{age}", f"s{j}", k-1, 21, v
    for arm, row in (("veto", 9), ("sham", 8)):
        for j, name in enumerate(NAMES):
            base = load(name)
            for k, w in enumerate([base, *noisy(base, .002, 8, 2080000+j)]):
                yield arm, name, k-1, 21, edited(w, row)


def digest(arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        x = np.ascontiguousarray(arrays[key])
        for item in (key, x.dtype.str, str(x.shape)):
            h.update(item.encode())
        h.update(x.tobytes())
    return h.hexdigest()


def weight_digest(w):
    return hashlib.sha256(b"".join(x.tobytes() for x in w)).hexdigest()


def conditional(w):
    """Conditional accuracy by arrival role, terminal arrival role, and answer position."""
    x, idx, _, size, f = rule(8)
    data = integrate(w, x, idx)[:, :3]
    q = idx[:, [1, 2, 0]].ravel()
    hit, mass = f*data, f*size
    last = idx[:, 2] == 9
    return np.r_[hit.sum(0)/mass.sum(0), hit[last].sum(0)/mass[last].sum(0),
                 np.bincount(q, weights=hit.ravel())*10]


def forecasts(cases):
    r = len(cases)
    both = np.zeros((r, 8, len(METHODS), 2))
    counters = np.zeros((r, 8, len(MODES), 5), np.int64)
    split = np.empty((r, 16))
    extra = []
    for t, (group, _, copy, _, w) in enumerate(cases):
        for n in LEVELS:
            cap = int(n*LEVEL)
            for j, mode in enumerate(MODES):
                p, cost, info = solve(w, cap, mode=mode)
                both[t, n-1, j] = (p, cost)
                counters[t, n-1, j] = info[:5]
                if j == 0:
                    both[t, n-1, -1] = (info[-1], cost)
            both[t, n-1, -3] = race_local.solve(w, int(n), "secant")
            both[t, n-1, -2] = lattice.estimate(w, cap)
        split[t] = conditional(w)
        if group in ("clean", "low", "high") and copy < 16:
            extra.append((t, [solve(w, n*LEVEL, seed=z)[:2] for n in PRIMARY for z in LAYOUTS] +
                             [estimate(w, n*LEVEL) for n in (16, 32)]))
        if (t+1) % 100 == 0:
            print("forecasts", t+1, "process CPU", round(process_time(), 2), flush=True)
    return dict(
        group=np.array([k[0] for k in cases]), base=np.array([k[1] for k in cases]),
        copy=np.array([k[2] for k in cases]), logn=np.array([k[3] for k in cases]),
        model=np.array([weight_digest(k[4]) for k in cases]),
        veto=np.array([veto(k[4]) for k in cases]),
        both=both, counters=counters, conditional=split,
        extra_ids=np.array([i for i, _ in extra]), extra=np.array([x for _, x in extra]))


def observed(w, n, serial):
    ref = reference(w, n, 2081000+serial)
    assert np.all(ref[:, 0].sum((1, 2, 3)) == n//2)
    rng = np.random.default_rng(2083000+serial)
    k = LEVELS*LEVEL//SAMPLE_OPS
    x = rng.standard_normal((8*k[-1], 10))
    p, q, _ = labels(w, x)
    draw = np.cumsum((p == q).reshape(8, -1), axis=1)[:, k-1]/k
    return ref, draw, sparse_ops(w, x[:k[-1]])


def read_forecasts():
    path = ROOT/"forecast.npz"
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def measure(start, stop):
    cases = list(suite())
    stop = min(stop, len(cases))
    data = read_forecasts()
    assert [weight_digest(row[4]) for row in cases] == list(data["model"])
    rows = []
    for i in range(start, stop):
        _, _, _, logn, w = cases[i]
        rows.append(observed(w, 2**logn, i))
        if len(rows) % 50 == 0:
            print("reference", start, i+1, "process CPU", round(process_time(), 2), flush=True)
    path = CACHE/f"observed_{start:04d}_{stop:04d}.npz"
    ref, draw, ops = map(np.array, zip(*rows))
    np.savez_compressed(path, ref=ref, iid=draw, sparse=ops, ids=np.arange(start, stop))
    print(path.name, "SHA", digest(dict(ref=ref, iid=draw, sparse=ops)))


def collect():
    parts = []
    for path in sorted(CACHE.glob("observed_*_*.npz")):
        with np.load(path) as z:
            parts.append({k: z[k] for k in z.files})
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.testing.assert_equal(data["ids"], np.arange(len(list(suite()))))
    np.savez_compressed(ROOT/"observed.npz", **data)
    print("Observed SHA", digest(data))


def replay():
    from verify import independent
    cases = list(suite())
    data = read_forecasts()
    with np.load(ROOT/"observed.npz") as z:
        truth = z["ref"]
    replica = []
    for i, (group, name, copy, logn, w) in enumerate(cases):
        if group == "low":
            assert estimate(w, LEVEL*8) == tuple(data["both"][i, 7, 0])
        if group == "low" and copy == 0:
            np.testing.assert_equal(reference(w, 2**logn, 2081000+i), truth[i])
            replica.append(w)
    independent(replica)
    print("Replayed all", DRAW["low"]*6, "low 7.2M predictions and charges, and", len(replica),
          "full reference histograms, bitwise.")


def trial():
    # This path uses development seeds only.
    cases = [("low", name, j, 20, noisy(load(name), .002, 1, 2098900+j)[0])
             for j, name in enumerate(NAMES)]
    for j, age in enumerate(AGES):
        cases.append(("early", "s2", j, 20, noisy(checkpoint(2, 2**age), .002, 1, 2098910+j)[0]))
    ws = [k[4] for k in cases]
    data = forecasts(cases)
    print("Dev shapes", {k: v.shape for k, v in data.items()})
    print("Incomplete per mode", (data["counters"][..., 0] != data["counters"][..., 1]).sum((0, 1)))
    print("Max charged / level", (data["both"][..., 1]/LEVELS[None, :, None]).max((0, 1)))
    assert np.all(np.isfinite(data["both"]))
    assert np.all(data["both"][:, :, 0, 1] <= LEVELS*LEVEL)
    assert np.all((data["conditional"] >= 0) & (data["conditional"] <= 1.0000000001))
    print("Dev reference", observed(ws[0], 2**18, 14990)[0].sum((0, 2, 3, 4)))


if __name__ == "__main__":
    t0 = perf_counter()
    stage = sys.argv[1]
    if stage == "trial":
        trial()
    elif stage == "forecast":
        d = forecasts(list(suite()))
        np.savez_compressed(ROOT/"forecast.npz", **d)
        print("Forecast SHA", digest(read_forecasts()), "layout", LAYOUT)
        print("Incomplete per mode", (d["counters"][..., 0] != d["counters"][..., 1]).sum((0, 1)))
        print("Max charged / level", (d["both"][..., 1]/LEVELS[None, :, None]).max((0, 1)))
        print("Sizes", np.unique(d["group"], return_counts=True))
    elif stage == "observe":
        measure(*map(int, sys.argv[2:]))
    elif stage == "collect":
        collect()
    elif stage == "replay":
        replay()
    else:
        raise ValueError(stage)
    print(stage, "wall", round(perf_counter()-t0, 3), "process CPU", round(process_time(), 3))
