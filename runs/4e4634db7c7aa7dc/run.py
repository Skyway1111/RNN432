"""No args: reproduce from scratch. Block names let the ledger lease be renewed."""
import resource
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from az import tiny
from predict import CUT, HERE, SEEDS, freeze
from train import ALT, OFFSET, TIMES, kernel, restore, run

FORECAST = '814f299aca42cc60d2dac389399a00e11abc17fc9194459327bb1b6c0fac4a65'
BASE = [f'base{i:02}' for i in range(16)]
MAIN = [*BASE, 'repeat', 'local', 'stock', 'restore', 'diagnose']
SCREEN = ['screen0', 'screen1']
LONG = [f'long{i:02}' for i in range(15)]
L_TIMES = np.array([*TIMES, *(2**i for i in range(15, 21))])


def design():
    csv = HERE/'forecasts.csv'
    assert sha256(csv.read_bytes()).hexdigest() == FORECAST
    s, F, H = np.loadtxt(csv, usecols=(0, 1, 2), dtype=int, delimiter=',', skiprows=1).T
    np.testing.assert_array_equal(s, SEEDS)
    group = F != H
    extra = group | (np.cumsum(~group) <= 256)
    return F, H, extra


def replay(i, x, extra):
    seed = int(SEEDS[i])
    weights, fork, stats = run(x, seed+OFFSET, 12 if extra else 8)
    at = np.searchsorted(TIMES, CUT)
    np.testing.assert_array_equal(weights[:at+1, 7], weights[:at+1, 0])
    np.testing.assert_array_equal(weights[at, :2], fork[:, 0])
    assert stats[1:5, 7].max() < 1e-12 and stats[5:7, 8].max() < 1e-12 and stats[5, 9] < 1e-12
    if extra:
        alt = run(x, seed+ALT, 2)[0]
        extension = np.concatenate([weights[:, 8:], alt], axis=1)
    else:
        extension = None
    return weights[:, :8].copy(), fork, stats, extension


def block(tmp, name, starts):
    F, H, extra = design()
    match = F == H
    pairs = np.column_stack([np.flatnonzero((F != 0) & (H == 0))[:len(LONG)],
                             np.flatnonzero((F == 0) & (H != 0))[:len(LONG)]])
    t0, t1 = time.process_time(), time.perf_counter()
    if name.startswith('base'):
        i = 128*int(name[4:])
        idx = np.arange(i, i+128)
    elif name == 'local':
        idx = np.flatnonzero((F == 0) != (H == 0))
        f, h = [tiny.forecast(starts, feedback=a) for a in (True, False)]
        change = np.sign(f[idx, :2]) != np.sign(h[idx, :2])
        assert np.all(change.sum(1) == 1)
        target = change.argmax(1)
    elif name == 'restore':
        idx = np.flatnonzero(~match)
        forks = []
        for key in BASE:
            with np.load(tmp/(key+'.npz')) as z:
                forks.append(z['fork'])
        forks = np.concatenate(forks)
    elif name == 'stock':
        idx = np.flatnonzero(~match)[:8]
    elif name == 'repeat':
        idx = np.r_[np.flatnonzero(~match)[:8], np.flatnonzero(match)[:8]]
    elif name.startswith('long'):
        idx = pairs[int(name[4:])]
    with ThreadPoolExecutor(2) as pool:
        if name in SCREEN:
            from diagnostics import screen
            out = screen(tmp, BASE, F, H, SCREEN.index(name), pool)
            idx = out['idx']
        elif name == 'diagnose':
            from diagnostics import diagnose
            out = diagnose(tmp, BASE, pairs.ravel(), starts, pool)
            idx = out['idx']
        elif name == 'restore':
            final = list(pool.map(restore, forks[idx], SEEDS[idx]+OFFSET))
            out = dict(idx=idx, final=np.stack(final))
        elif name == 'stock':
            from check import stock
            out = dict(idx=idx, path=stock(starts[idx], SEEDS[idx]+OFFSET))
        elif name == 'local':
            def only(i, j):
                return run(starts[i], int(SEEDS[i])+OFFSET, target=j)
            out = dict(idx=idx, target=target, path=np.stack(list(pool.map(only, idx, target))))
        elif name.startswith('long'):
            path = np.stack(list(pool.map(lambda i: run(starts[i], int(SEEDS[i])+OFFSET, 2, L_TIMES)[0], idx)))
            out = dict(idx=idx, path=path)
        else:
            result = list(pool.map(lambda i: replay(i, starts[i], extra[i]), idx))
            p, b, d, e = zip(*result)
            out = dict(idx=idx, path=np.stack(p), fork=np.stack(b), stats=np.stack(d),
                       sub=idx[extra[idx]], more=np.stack([a for a in e if a is not None]))
    cost = [time.process_time()-t0, time.perf_counter()-t1, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]
    np.savez(tmp/name, **out, cost=cost)
    print(f'{name} N={len(idx)} extra={len(out.get("sub", []))} cpu={cost[0]:.2f}s wall={cost[1]:.2f}s '
          f'maxrss={cost[2]}KiB', flush=True)


def main(tmp, parts):
    if not parts or 'audit' in parts:
        from check import check
        freeze()
        check()
    if not parts or set(parts)-{'report','warm','audit'}:
        starts = np.stack([tiny.initial(int(s)) for s in SEEDS])
        kernel()
        if not parts or 'local' in parts:
            kernel('local')
        if not parts or 'restore' in parts:
            kernel('restart')
        keys = [*MAIN, *LONG, *SCREEN]
        for name in parts or keys:
            assert name in keys
            block(tmp, name, starts)
    if not parts or 'report' in parts or 'warm' in parts:
        from report import report
        report(tmp, warm='warm' in parts)


if __name__ == '__main__':
    if sys.argv[1:]:
        (HERE/'.cache').mkdir(exist_ok=True)
        main(HERE/'.cache', sys.argv[1:])
    else:
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            main(Path(tmp), [])
