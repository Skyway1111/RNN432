"""Train and test independently. Store fitted coefficients, validation choices and raw counts."""
from hashlib import sha256
from resource import getrusage, RUSAGE_SELF
from time import monotonic, process_time
import sys
import numpy as np

from cases import GROUPS, HERE, ROOT, Net, weights
from learn import ARMS, Learner, Rule


def save(path, arrays, count=None):
    for key, a in arrays.items():
        assert np.isfinite(a).all(), key
    if path.exists():
        with np.load(path) as ref:
            assert set(ref.files) == set(arrays)
            for key, a in arrays.items():
                b = ref[key]
                np.testing.assert_array_equal(a, b[:count], err_msg=key)
        status = 'identical replay'
    else:
        assert count is None
        tmp = path.with_suffix('.pending.npz')
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
        status = 'saved'
    print(status, path.name, path.stat().st_size, sha256(path.read_bytes()).hexdigest())


def assemble(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def fit(net, i, dev=False):
    a = Learner(net, ROOT+i, ROOT+i+(100 if dev else 1000), ROOT+i+(200 if dev else 4000))
    rules = {arm: a.fit(arm) for arm in ARMS}
    beta = {arm: rule.beta for arm, rule in rules.items()}
    status = [[r.step, r.dose, *r.score] for r in rules.values()]
    return dict(scale=.05*a.drive, tau=a.tau, base=a.base, valid=np.array(status), **beta)


def unpack(f, i):
    return {arm: Rule(arm, f[arm][i], f['scale'][i], int(step), dose, np.array(s))
            for arm, (step, dose, *s) in zip(ARMS, f['valid'][i])}


def run(mode, group, count=None):
    start, wall = process_time(), monotonic()
    dev = group == 'dev'
    index = 8600 if dev else GROUPS[group][0]
    seeds, ww = weights(group)
    n = count or len(seeds)
    assert n <= len(seeds)
    print(mode, group, n, 'starts', seeds[0], seeds[n-1], 'offset', index)
    if mode == 'test' and not dev:
        with np.load(HERE/f'fit_{group}.npz') as src:
            fits = dict(src)
            np.testing.assert_array_equal(seeds, fits['ids'])
    out = []
    for j in range(n):
        i = index+j
        net = Net.read(ww[j, 0])
        if mode == 'fit':
            row = fit(net, i)
        else:
            from score import test
            rules = unpack(assemble([fit(net, i, True)]), 0) if dev else unpack(fits, j)
            row = test(ww[j], i, rules, group)
        row['ids'] = seeds[j]
        out.append(row)
        if (j+1)%8 == 0 or j+1 == n:
            print(group, j+1, 'CPU %.3f wall %.3f RSS KiB %d' % (
                process_time()-start, monotonic()-wall, getrusage(RUSAGE_SELF).ru_maxrss), flush=True)
    if not dev:
        save(HERE/f'{mode}_{group}.npz', assemble(out), count)


if __name__ == '__main__':
    mode, group = sys.argv[1:3]
    assert mode in ('fit', 'test')
    run(mode, group, int(sys.argv[3]) if len(sys.argv) > 3 else None)
