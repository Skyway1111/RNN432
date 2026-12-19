"""Matched native shadows and projected AdamW updates with unmodified local moments."""
from copy import deepcopy
import sys

import numpy as np

from arms import interventions, online, edited
from base import (data, digest, draw, ETA, generator, log, NSTEP, OBS, pack, params, prefix,
                  restore, save, vector, zoo)


def force(state, weight):
    for p, value in zip(params(state), np.split(weight, [16, 272])):
        p.detach().numpy()[:] = value.reshape(tuple(p.shape))


def run(seed, model, b, repeat=False, continuous=False):
    init, stream = prefix(seed) if continuous else restore(seed, b)
    if continuous:
        np.testing.assert_array_equal(pack(init), b['fork'])
        np.testing.assert_array_equal(stream.get_state().numpy(), b['rg'])
    if repeat:
        stream = generator(seed+2000)
    o = model['M_O']
    others = np.setdiff1d(np.arange(432), o)
    ids = {key: model['M_'+mask] for key, (mask, _) in interventions(model).items()}
    arms = online(model)
    if repeat:
        arms = {k: arms[k] for k in ('C', 'S', 'grad', 'rand')}
    else:
        arms['B'] = ('A', None)
    states = {key: deepcopy(init) for key in ('N', 'Z', *arms)}
    history = {k: [] for k in states}
    last = {k: b['fork'][0].astype(float) for k in states}
    lengths = np.zeros((len(states), 4))
    mismatch = clipped = dose_gap = 0
    for t, eta in enumerate(ETA):
        x, y = draw(stream)
        now = {}
        for key, st in states.items():
            assert st[1].param_groups[0]['lr'] == eta
            zoo.update(st, x, y['N' if key == 'N' else 'Z'])
            w = vector(st).numpy().astype(float)
            if key == 'Z':
                z = w
                dz = z-last['Z']
                updates = dict(edited(model, now['N'], z))
                length = np.linalg.norm(updates['A']-z)
                for name, a in updates.items():
                    if name.startswith('e_') or name in ('null', 'sham', 'mirror'):
                        dose_gap = max(dose_gap, abs(np.linalg.norm(a-z)-length))
            elif key in arms:
                edit, free = arms[key]
                if key == 'B':
                    # Keep the full step length at stock Z while preserving the imposed N trajectory.
                    fixed = now['N'][o]-last[key][o]
                    remain = dz@dz-fixed@fixed
                    clipped += int(remain < 0)
                    step = w[others]-last[key][others]
                    w[others] = last[key][others]+step*np.sqrt(max(remain, 0)/(step@step))
                anchor = updates[edit]
                if free is None:
                    q = ids[edit]
                    w[q] = anchor[q]
                else:
                    anchor = anchor.copy()
                    anchor[free] = w[free]
                    w = anchor
                force(st, w)
                w = w.astype(np.float32).astype(float)
                if key == 'B':
                    mismatch = max(mismatch, abs(np.linalg.norm(w-last[key])/np.linalg.norm(dz)-1))
                if t == 0 and key != 'B':
                    np.testing.assert_array_equal(w, updates[edit].astype(np.float32))
                if edit == 'A':
                    np.testing.assert_array_equal(w[o], now['N'][o])
            now[key] = w
        for j, (key, w) in enumerate(now.items()):
            move = w-last[key]
            dev = move-dz
            lengths[j] += [np.linalg.norm(move), move@move, np.linalg.norm(dev), dev@dev]
            if t+1 in OBS:
                history[key].append(w.astype(np.float32))
        last = now
    assert dose_gap < 1e-10
    assert mismatch < 1e-3 or clipped
    assert all(st[2].last_epoch == NSTEP+len(ETA) for st in states.values())
    return dict(**{k: np.stack(v) for k, v in history.items()},
                step_stats=lengths, checks=np.array([mismatch, clipped, dose_gap]))


def weights(raw):
    return {k: a for k, a in raw.items() if k not in ('step_stats', 'checks')}


def audit(model, result):
    actual = weights(result)
    for key, (edit, free) in online(model).items():
        if key not in actual:
            continue
        n, z = actual['N'].astype(float), actual['Z'].astype(float)
        anchor = dict(edited(model, n, z))[edit]
        if free is None:
            mask = model['M_'+interventions(model)[edit][0]]
        else:
            mask = np.setdiff1d(np.arange(432), free)
        np.testing.assert_array_equal(actual[key][:, mask], anchor[:, mask].astype(np.float32))
    if 'B' in actual:
        o = model['M_O']
        np.testing.assert_array_equal(actual['B'][:, o], actual['N'][:, o])


def store(seed):
    model, b = data('pred', seed), data('fork', seed)
    for repeat, kind in enumerate(('trial', 'repeat')):
        result = run(seed, model, b, repeat)
        audit(model, result)
        save(kind, seed, **result)
        log(kind, seed, digest(*result.values()))


if __name__ == '__main__':
    for seed in range(*map(int, sys.argv[1:])):
        store(seed)
