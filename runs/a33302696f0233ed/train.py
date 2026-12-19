"""Matched native shadows and projected AdamW updates with unmodified local moments."""
from copy import deepcopy
import sys

import numpy as np
import torch

from arms import interventions, online, edited
from base import (data, digest, draw, ETA, generator, log, NSTEP, OBS, T, pack, params, prefix,
                  restore, save, vector, zoo)

LATE = {'last4': 4, 'last16': 16}


def force(state, weight):
    for p, value in zip(params(state), np.split(weight, [16, 272])):
        p.detach().numpy()[:] = value.reshape(tuple(p.shape))


def cross_update(key, state, o, a, b, x, target):
    """Only the imposed part of the state is varied between probabilities and derivatives."""
    net, opt, schedule = state
    mask = o-16
    r = net[0].weight_hh_l0.detach().view(-1).numpy()
    if key == 'D':
        r[mask] = a[o]
        zoo.update(state, x, target)
        return

    def scores():
        return net[1](net[0](x[..., None])[1][0])

    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        if key == 'J':
            r[mask] = a[o]
        z = scores()
        r[mask] = (a if key == 'P' else b)[o]
    j = scores()
    torch.nn.functional.cross_entropy(z+(j-j.detach()), target).backward()
    opt.step()
    schedule.step()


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
        arms.update({key: ('A', None) for key in ('B', 'P', 'J', 'D', *LATE)})
    states = {key: deepcopy(init) for key in ('N', 'Z', *arms)}
    history = {k: [] for k in states}
    last = {k: b['fork'][0].astype(float) for k in states}
    lengths = np.zeros((len(states), 4))
    mismatch = clipped = dose_gap = 0
    for t, eta in enumerate(ETA):
        x, y = draw(stream)
        now = {}
        if not repeat:
            for key, steps in LATE.items():
                if t == T-steps:
                    states[key] = deepcopy(states['Z'])
                    force(states[key], last[key])
        for key, st in states.items():
            if key in LATE and t < T-LATE[key]:
                now[key] = updates['A']
                continue
            assert st[1].param_groups[0]['lr'] == eta
            if key in ('P', 'J', 'D'):
                cross_update(key, st, o, last['Z'], last[key], x, y['Z'])
            else:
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
                if (t == 0 and key != 'B') or key == 'D':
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
    for key in ('B', 'P', 'J', 'D', *LATE):
        if key not in actual:
            continue
        o = model['M_O']
        np.testing.assert_array_equal(actual[key][:, o], actual['N'][:, o])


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
