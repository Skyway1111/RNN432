"""Independent Torch/autograd and stock AdamW check of the FP64 interventions."""
import time

import numpy as np
import torch as th

from core import AGE, BATCH, D, N, STOP, seed
from events import ARMS, INJECT
from follow import MEASURES, panels

VERIFY = 'AERISHLhlB'


def forward(w, x, mask=None):
    a, r, o = w.split([D, D*D, N*D])
    h = w.new_zeros((len(x), D))
    masks = []
    for k, col in enumerate(x.T):
        u = th.nn.functional.linear(h, r.view(D, D))+a*col[:, None]
        h = th.relu(u)
        masks.append(u > 0)
        if mask is not None:
            h = h.detach()+(u-u.detach())*mask[k]
    return th.nn.functional.linear(h, o.view(N, D)), th.stack(masks)


def draw(rng):
    x = th.tensor(rng.standard_normal((BATCH, N)), dtype=th.float32).double()
    return x, th.sort(x, dim=1, stable=True).indices[:, -2]


def gradient(w, x, y, mask=None):
    w = w.detach().requires_grad_(True)
    logit, f = forward(w, x, mask)
    loss = th.nn.functional.cross_entropy(logit, y)
    return th.autograd.grad(loss, w)[0], f


def restore(state, t):
    w, m, v = th.tensor(state)
    w = th.nn.Parameter(w)
    opt = th.optim.AdamW([w], weight_decay=.001)
    opt.state[w] = dict(step=th.tensor(float(AGE+t-1)), exp_avg=m, exp_avg_sq=v)
    return w, opt


def step(pair, x, y, t, inherit=None, addition=None):
    w, opt = pair
    grad, f = gradient(w, x, y, inherit)
    w.grad = grad if addition is None else grad+th.as_tensor(addition)
    k = AGE+t-1
    opt.param_groups[0]['lr'] = .01*min(1., k/16384)*max(.01, .01**(2*k/2**20))
    opt.step()
    return grad.numpy(), f


def other_gates(w, x, y, f, e, s):
    t, row, u = e['flips'][0]
    g, k, c, hr, hu, lr, lu = e['loc']
    biggest = 0.
    for arm, (q, b, j) in zip('GKCHL', [(t, row, g), (k, row, u), (t, c, u), (t, hr, hu), (t, lr, lu)]):
        mask = f[:, b:b+1].clone()
        x0, y0 = x[b:b+1], y[b:b+1]
        nominal = gradient(w, x0, y0, mask)[0]
        mask[q, 0, j].logical_not_()
        toggled = gradient(w, x0, y0, mask)[0]
        alt = (toggled-nominal).numpy()*s
        goal = e['inj'][INJECT.index(arm)]*s
        alt *= np.linalg.norm(goal)/max(np.linalg.norm(alt), 1.e-90)
        biggest = max(biggest, np.linalg.norm(alt-goal))
    return biggest


def exact_choices(i, obs, e):
    x, _ = panels(i < 0)
    x = th.from_numpy(x)
    y = x.topk(2, 1).indices[:, 1]
    checked = 0
    at = ('AEISBW', 'AERFIdB', 'AEIHLB', 'AERFISBCW')
    for j, names in enumerate(at):
        choices = {a: forward(th.from_numpy(obs['observed'][j, ARMS.index(a)]), x)[0].argmax(1)
                   for a in names}
        if j == 0:
            w = obs['observed'][0, 0]+e['pred'][0, 0]
            choices['*'] = forward(th.from_numpy(w), x)[0].argmax(1)
        base = choices['A']
        for a, c in choices.items():
            row = (obs['predicted'][0, 0] if a == '*' else obs['event_choices'][j, ARMS.index(a)]).sum(-1)
            moved = c != base
            vals = (moved, (base != y) & (c == y), (base == y) & (c != y),
                    moved & (c == choices['E']), moved & (c == choices['I']))
            for col, v in zip(('change', 'fix', 'harm', 'matchE', 'matchI'), vals):
                assert int(v.sum()) == row[MEASURES.index(col)], (i, j, a, col)
                checked += 1
    return checked


def verify(i, stream, bank, e, obs, replay=False):
    rng = np.random.default_rng(seed(i, 2+stream))
    t = int(e['t'])
    if replay:
        edited = bank['state'].copy()
        edited[1] *= 1.-1./4096
        a, b = (restore(v, 1) for v in (bank['state'], edited))
    for k in range(1, t):
        x, y = draw(rng)
        if replay:
            assert th.equal(step(a, x, y, k)[1], step(b, x, y, k)[1])
    if replay:
        np.testing.assert_allclose(np.stack([a[0].detach().numpy(), b[0].detach().numpy()]),
                                   e['before'][:, 0], atol=1e-11, rtol=0)
    if t > STOP:
        return np.zeros(7)
    states = {a: restore(e['before'][int(a in 'ER')], t) for a in VERIFY}
    x, y = draw(rng)
    before = states['A'][0].detach().clone()
    ga, ref = step(states['A'], x, y, t)
    ge, flags = step(states['E'], x, y, t)
    gr, _ = step(states['R'], x, y, t, ref)
    np.testing.assert_array_equal(th.nonzero(flags != ref).numpy(), e['flips'])
    gerr = np.max(abs(e['grad']-np.stack([ga, ge, gr])))
    other = other_gates(before, x, y, ref, e, bank['s'])
    for a in VERIFY[3:]:
        if a == 'B':
            mask = ref.clone()
            mask[tuple(e['flips'][0])].logical_not_()
            gb = step(states[a], x, y, t, inherit=mask)[0]
            gerr = max(gerr, np.max(abs(gb-e['bit'])))
        else:
            extra = ge-gr if a == 'I' else e['inj'][INJECT.index(a)]
            step(states[a], x, y, t, addition=extra)
    diff = 0
    err = 0.
    for h in range(1, 9):
        x, y = draw(rng)
        for a, pair in states.items():
            _, flags = step(pair, x, y, t+h)
            if a == 'A':
                ref = flags
            idx = ARMS.index(a)
            diff += int((flags != ref).sum().item() != obs['count'][h-1, idx])
            if h == 4:
                err = max(err, np.max(abs(pair[0].detach().numpy()-obs['observed'][0, idx])))
    n = exact_choices(i, obs, e)
    return np.array([1, gerr, other, diff, err, n, int(replay)])


def check(starts):
    from run import get
    t = time.process_time()
    checks = []
    for n, i in enumerate(starts):
        bank = get('cut', i)
        for stream in range(2):
            checks.append(verify(i, stream, bank, get('event', i, stream), get('path', i, stream), n%8 == 0))
        if (n+1)%16 == 0:
            print('independent', i, 'CPU s', round(time.process_time()-t, 2), flush=True)
    rows = np.stack(checks)
    print('Torch stock: events, largest gradient and other direction errors, mismatched counts / checks, '
          'max h=4 weight error, recounted choices, events including pre-T replay')
    print(int(rows[:, 0].sum()), *rows[:, 1:3].max(0), int(rows[:, 3].sum()), '/',
          int(rows[:, 0].sum())*len(VERIFY)*8, rows[:, 4].max(), *rows[:, 5:].sum(0).astype(int))
    assert rows[:, 1].max() < 1.e-10 and rows[:, 2].max() < 1.e-8
    assert not rows[:, 3].any() and rows[:, 4].max() < 1.e-10
