"""Two-step minimum classifier, independent starts and matched suffixes."""
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from az import tiny
from experiments.tiny_feedback import design

HERE = Path(__file__).resolve().parent
TMP = HERE / '.cache'
TMP.mkdir(exist_ok=True)
B, BLOCK, CUT, WARM, END = 1024, 512, 8192, 16384, 32768
assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['OPENBLAS_NUM_THREADS'] == '1'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def rates(t):
    return .04/np.sqrt(2)*np.minimum(t/WARM, 1)*.01**(2*t/1048576)


def rng(seed, stage):
    return np.random.default_rng([int(seed), stage])


def stack(rows):
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


def take(data, ix):
    return {k: v[ix] for k, v in data.items()}


def digest(data):
    h = hashlib.sha256()
    for v in data.values():
        h.update(np.ascontiguousarray(v))
    return h.hexdigest()


def load(name):
    with np.load(HERE / (str(name)+'.npz')) as z:
        return dict(z)


def save(name, z):
    for key, values in z.items():
        if not np.isfinite(values).all():
            raise ValueError((name, key, 'nonfinite'))
    np.savez_compressed(HERE/(str(name)+'.npz'), **z)
    print(name, len(z['seed']), digest(z), flush=True)


def check_rows(z, indices, repeat):
    for i in indices:
        a = repeat(i)
        for k, v in a.items():
            np.testing.assert_array_equal(z[k][i], v, err_msg=f"{i=} {k=}")
    print('bitwise repeat', z['seed'][list(indices)], flush=True)


def paired(fn, jobs):
    # Main thread computes one row while the helper computes the other.
    jobs = iter(jobs)
    with ThreadPoolExecutor(1) as helper:
        for job in jobs:
            other = next(jobs, None)
            if other is None:
                yield fn(job)
            else:
                pending = helper.submit(fn, other)
                yield fn(job)
                yield pending.result()


def blocks(tag, fn, jobs, n=8):
    paths = []
    for start in range(0, len(jobs), n):
        path = TMP/f'{tag}-{start:04d}.npz'
        paths.append(path)
        count = min(n, len(jobs)-start)
        if not path.exists():
            tick = time.process_time()
            z = stack(list(paired(fn, jobs[start:start+count])))
            np.savez(path, **z)
            print(tag, start+count, 'block CPU', round(time.process_time()-tick, 3), flush=True)
        else:
            with np.load(path) as z:
                assert len(z['seed']) == count
    parts = [dict(np.load(p)) for p in paths]
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def support(w):
    """Check both vertical rays and finite gate knots with exact dyadic arithmetic."""
    frac = [v.as_integer_ratio() for v in w]
    scale = max(d for _, d in frac)
    a, b, r, s, u, v, i, j, l, m = [n*(scale//d) for n, d in frac]
    def score(x, y):
        return (l-i)*max(0, x) + (m-j)*max(0, y)
    z = [score(a,b), score(-a,-b)]
    for t in (-1, 1):
        x, y = max(0, t*a), max(0, t*b)
        f, g = r*x+s*y, u*x+v*y
        z.append(score(f,g))
        if a:
            z.append(score(0, (a*g-b*f)*(1 if a>0 else -1)))
        if b:
            z.append(score((b*f-a*g)*(1 if b>0 else -1), 0))
    return int(min(z)<0)-int(max(z)>0) if any(z) else 2


def supports(w):
    return np.fromiter(map(support, w.reshape(-1,10)), np.int8).reshape(w.shape[:-1])


def starts(lo, hi):
    return np.stack([tiny.initial(i) for i in range(lo, hi)])


def prefix(job):
    seed, start = job
    data = rng(seed, 0)
    state = np.zeros((1, 3, 10))
    state[0, 0] = start
    out = np.empty((BLOCK,1,10))
    release = np.full((1,2), 1536, np.int32)
    run = tiny._kernel()
    for t in range(0, CUT, BLOCK):
        run(t, BLOCK, 1, data.standard_normal((BLOCK,2,B)), state, out, release)
    w = state[0,0]
    k = int(np.argmax(abs(w[:2])))
    p = int(np.sign(w[k]))
    a = abs(w[1-k])
    y = support(w)
    group = -1 if y == 2 else 3 if y == 0 else 1 if a<=.06 else 2 if a>=.55 else 0
    return dict(seed=seed, start=start, state=state[0], k=k, p=p, side=y, group=group)


def screen(n):
    lo, hi = 1940000, 1958000
    w = starts(lo, hi)
    sign = design(w)[0]
    ix = np.flatnonzero(sign[:,0] != sign[:,1])
    print('starts, flagged', len(w), len(ix), flush=True)
    tiny._kernel()
    z = blocks('screen', prefix, [(int(lo+i), w[i]) for i in ix[:n]], 32)
    print('G counts tie/selected/low/high/both', np.bincount(z['group']+1))
    save('prefix', z)


def cohort(n):
    z = load('prefix')
    ix = np.flatnonzero(z['group'] == 0)
    assert len(ix) >= n
    return take(z, ix[:n])


def old(n):
    z = load(TMP/'old')
    idx = np.flatnonzero(z['group']==0)[:n]
    return dict(seed=z['seed'][idx], start=z['start'][idx], state=z['duo'][idx,0],
                **{key:z[key][idx] for key in ('k','p','side','group')})


def development():
    z = old(4)
    tiny._kernel()
    tick = time.process_time()
    check_rows(z, range(4), lambda i: prefix((z['seed'][i], z['start'][i])))
    print('CPU/eligible prefix', (time.process_time()-tick)/4)
    w = starts(1959800,1960000)
    print('dev 200, conflicts by count', np.bincount(((w[:,8:]-w[:,6:8])*w[:,:2]>0).sum(1)))


if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'dev':
        development()
    else:
        screen(int(sys.argv[1]))
