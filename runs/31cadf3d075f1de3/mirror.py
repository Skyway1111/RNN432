"""Reflect the wrong-class teacher assignments; separately match induced gradient RMS."""
import math
import sys
import time

import numpy as np
import torch as th

import pulse as p

KEYS = [(a, t) for t in (512, 1024) for a in ('N', 'X', 'G')]


def vjp(z, net, delta, retain):
    parts = th.autograd.grad(z, tuple(net.parameters()), delta/len(z), retain_graph=retain)
    return th.nn.utils.parameters_to_vector(parts)


def train(seed, check=False):
    g = th.Generator().manual_seed(seed+1000000)
    h = th.Generator().manual_seed(seed+3000000)
    states = [p.model(seed)]
    states.append(p.fork(states[0]))
    diagnostics, weights, health = [], [], []
    for t in range(1024):
        if t % 512 == 0:
            counts = [[0, 0., 0., 0., 0., 0., np.inf, 0] for _ in states]
        x, y = p.batch(g)
        if t < 512:
            target, a, edits = p.edits(x, y, h)
            reflected = 2*a.gather(1, y[:, None])*target/.9-a
            delta = reflected-target
            net = states[1][0]
            z = p.logits(net, x)
            u = vjp(z, net, edits['A'], True)
            v = vjp(z, net, delta, True)
            scale = (u.norm()/v.norm()).item()
            assert math.isfinite(scale) and scale > 0
            verify = t % 64 == 0 or check
            mismatch = 0.
            if verify:
                matched = vjp(z, net, scale*delta, False)
                mismatch = abs((matched.norm()/u.norm()).item()-1)
                assert mismatch < 2e-5
            err = (reflected-a).gather(1, y[:, None]).abs().max().item()
            power = (reflected.square().sum(1)-a.square().sum(1)).abs().max().item()
            edit = (delta.square().sum(1)-edits['A'].square().sum(1)).abs().max().item()
            assert max(err, power, edit) < 2e-6
            diagnostics.append([scale, u.norm().item(), v.norm().item(), err, power, edit, mismatch])
            changes = [delta+edits['F'], scale*delta+edits['F']]
        else:
            changes = [None, None]
        for state, change, row in zip(states, changes, counts, strict=True):
            p.update(state, t, x, y, change, row)
        if t+1 in (512, 1024):
            for state, row in zip(states, counts, strict=True):
                w = p.vector(state[0])
                weights.append(w)
                row[1] /= row[0]
                row[4] /= row[0]
                health.append(row+[abs(w).max()])
    return dict(weights=np.stack(weights), health=np.array(health), diagnostics=np.array(diagnostics))


def pack(count):
    from score import FIELDS, evaluate
    seeds = np.arange(p.FIRST, p.FIRST+count)
    rows = []
    for seed in seeds:
        with np.load(p.CACHE/f'mirror{seed}.npz') as raw:
            rows.append({k: raw[k] for k in raw.files})
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    with np.load(p.ROOT/'data.npz') as raw:
        np.testing.assert_array_equal(seeds, raw['seeds'][:count])
        w = np.empty((count, len(KEYS), 432), dtype=np.float32)
        w[:, [0, 3]] = raw['weights'][:count, [p.KEYS.index(('N', t)) for t in (512, 1024)]]
        w[:, [1, 2, 4, 5]] = data.pop('weights')
    names, steps = zip(*KEYS)
    np.savez_compressed(p.ROOT/'mirror.npz', **data, weights=w, names=names, steps=steps, seeds=seeds,
                        scores=evaluate(w, KEYS, 0), fields=FIELDS, health_fields=p.HEALTH,
                        health_index=[1, 2, 4, 5],
                        diagnostics_fields=['alpha', 'Mnorm', 'Xnorm', 'yerr', 'powererr', 'editerr', 'vjpErr'])


if __name__ == '__main__':
    p.setup()
    if sys.argv[1] == 'pack':
        pack(int(sys.argv[2]))
    elif sys.argv[1] == 'check':
        data = train(0, True)
        print('Development s0 max correct-target, norm2, edit2, induced RMS rel error',
              data['diagnostics'][:, 3:].max(0))
    else:
        for seed in map(int, sys.argv[1:]):
            start = time.process_time()
            np.savez(p.CACHE / f'mirror{seed}.npz', **train(seed))
            print(f'mirror seed={seed} cpu={time.process_time()-start:.3f}s', flush=True)
