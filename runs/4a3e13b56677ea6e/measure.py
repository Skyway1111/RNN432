"""Held-out decisions, paired error transitions and common component of the decision normal."""
import sys
from train import ALL, CACHE, GRID, HERE, TRACK, WARM, cost, setup

import numpy as np
import torch as th
from az.model import W, logits, trace
from az.zoo import checkpoint
from experiments.common import exact_acc, order_stat_means
from forecast import EARLY, TIMES

SEEDS = np.arange(43200, 43264)
DATES = np.arange(0, WARM+1, GRID)
FULL = np.r_[EARLY, TIMES]
CHUNK = 16384
NAMES = ['A', 'O', 'D', 'gain', 'loss', 'wrong_switch', 'common', 'zero']


def cases(device, seed):
    x = th.randn(4*CHUNK, 10, dtype=th.float64, generator=th.Generator().manual_seed(seed))
    mu = th.tensor(order_stat_means())
    rank = x.argsort(descending=True)
    reflected = x - 2*x.mean(-1, keepdim=True)
    ordered = mu[rank.argsort()]
    for v in [reflected, ordered]:
        assert th.equal(rank, v.argsort(descending=True))
    return tuple(v.to(device) for v in [x, reflected, ordered, rank[:, 1]])


def forward(ws, x, normal=False):
    wi = ws[:, None, :16]
    wh = ws[:, 16:272].reshape(-1, 16, 16)
    wo = ws[:, 272:].reshape(-1, 10, 16)
    h = ws.new_zeros(len(ws), len(x), 16)
    gates = []
    for v in x.unbind(-1):
        h = (h.bmm(wh.mT) + v[:, None]*wi).relu_()
        if normal:
            gates.append(h > 0)
    z = h.bmm(wo.mT)
    if not normal:
        return z.argmax(-1)

    # Backpropagate the top-two gap through the actual gates.
    row = th.arange(len(ws), device=x.device)[:, None]
    a, b = z.topk(2).indices.unbind(-1)
    grad = wo[row, a] - wo[row, b]
    components = []
    for gate in reversed(gates):
        grad *= gate
        components.append((grad*wi).sum(-1))
        grad = grad.bmm(wh)
    return z, th.stack(components[::-1], -1)


def measure(ws, x, reflected, ordered, y):
    z, grad = forward(ws, x, True)
    a = z.argmax(-1)
    b = forward(ws, reflected)
    c = forward(ws, ordered)
    right = a == y
    other = b == y
    flip = a != b
    sq = grad.square().sum(-1)
    frac = grad.sum(-1).square() / (10*sq.clamp_min(1e-300))
    stats = [right, c == y, flip, ~right & other, right & ~other, flip & ~right & ~other, frac, sq == 0]
    return th.stack([v.sum(-1) for v in stats], -1)


def unpack(w):
    return W(w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16))


def check(device):
    cases0 = [v[:128] for v in cases(device, 302156)]
    x = cases0[0]
    refs = [checkpoint(j, n) for j, n in [(0, 0), (2, 2**22), (4, 2**24)]]
    ws = th.tensor(np.array([np.concatenate([a.ravel() for a in w]) for w in refs]), device=device)
    z, grad = forward(ws, x, True)
    th.testing.assert_close(z, logits(refs, x.expand(len(refs), -1, -1)))
    for i, w in enumerate(refs):
        _, _, jac = trace(w, x, jacobian=True)
        a, b = z[i].topk(2).indices.unbind(-1)
        k = th.arange(len(x), device=device)
        th.testing.assert_close(grad[i], jac[k, a] - jac[k, b])
    summary = measure(ws, *cases0)
    assert th.equal(summary[:, 2], summary[:, 3:6].sum(1))
    print(f'{device}: ranks preserved, logits and gap gradients match az.model on 3 archived checkpoints')


def observations(seed, data, w, dates=DATES):
    out = np.full((*w.shape[:3], len(NAMES)), np.nan)
    for j, t in enumerate(dates):
        if t not in FULL and seed != 302156:
            continue
        arms = min(w.shape[1], len(ALL) if t <= 4096 else len(ALL)-1)
        weights = w[:, :arms, j].reshape(-1, 432)
        n = 4*CHUNK if t in FULL else CHUNK
        batches = []
        for block in np.array_split(weights, len(weights)//16):
            ws = th.as_tensor(block, device='cuda', dtype=th.float64)
            counts = sum(measure(ws, *(v[k:k+CHUNK] for v in data)) for k in range(0, n, CHUNK))
            batches.append(counts/n)
        out[:, :arms, j] = th.cat(batches).cpu().numpy().reshape(len(w), arms, -1)
        if t in FULL:
            print(f'test={seed} t={t} n={n} arms={arms} seeds={len(w)}')
    ok = np.isfinite(out[..., 0])
    assert np.isfinite(out[ok]).all()
    assert ((out[ok] >= 0) & (out[ok] <= 1)).all()
    np.testing.assert_array_equal(out[ok][:, 2], out[ok][:, 3:6].sum(1))
    return out


def collect():
    w = np.full((len(SEEDS), len(ALL), len(DATES), 432), np.nan, np.float32)
    for i, seed in enumerate(SEEDS):
        with np.load(CACHE / f'{seed}.npz') as raw:
            for arm, key in enumerate(TRACK):
                arr = raw[key]
                w[i, arm, :len(arr)] = arr
    assert np.isfinite(w[:, :-1]).all() and np.isfinite(w[:, -1, :9]).all()
    primary, repeat = [observations(seed, cases('cuda', seed), w) for seed in (302156, 302157)]
    assert np.all(primary[:, :1, 0] == primary[:, :, 0])
    counts = np.where(np.isin(DATES, FULL), 4*CHUNK, CHUNK)
    np.savez_compressed(HERE / 'scores.npz', primary=primary, repeat=repeat[:, :, FULL//GRID],
                        seeds=SEEDS, arms=ALL, t=DATES, n=counts, fields=NAMES)


def enumerate_orders():
    mu = order_stat_means()
    exact = []
    for seed in SEEDS:
        with np.load(CACHE / f'{seed}.npz') as raw:
            row = []
            for key in TRACK[:2]:
                p, gap, _ = exact_acc(unpack(raw[key][4096//GRID]), mu)
                row += [float(p), gap]
            exact.append(row)
    np.save(HERE / 'orders.npy', np.array(exact))
    print('Exact enumeration at step 4096, n=10! per model, 64 paired seeds, ARC and fast')


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check('cpu')
    else:
        setup()
        if sys.argv[1] == 'score':
            check('cuda')
            collect()
        elif sys.argv[1] == 'short':
            w = np.stack([np.load(CACHE / f'cycle{seed}.npy') for seed in SEEDS])
            s = observations(302156, cases('cuda', 302156), w, FULL)
            np.save(HERE / 'short.npy', s)
        elif sys.argv[1] == 'exact':
            enumerate_orders()
        else:
            raise ValueError(sys.argv[1])
        cost()
