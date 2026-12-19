"""What path carries the effect of a one-time edit to stored momentum?"""
import numpy as np
import torch
from torch.nn.functional import cross_entropy

from az import zoo
from experiment import CACHE, COUNT, digest, draw, fetch, restore, seed
from measure import changes, choice, vector
from modes import AGE, ARMS, TIMES

BRANCHES = ('G', 'P', 'V', 'early', 'late')
STOPS = (4, 16, 64)


def forward(net, x):
    states, last = net[0](x[..., None])
    return states.detach(), net[1](last[0])


@torch.no_grad()
def gate_delta(net, x, h, ref, error):
    """Change backward masks only. All presynaptic values are from the edited arm."""
    wi, r, o = net.parameters()
    own = error @ o
    diff = torch.zeros_like(own)
    da, dr = torch.zeros_like(wi), torch.zeros_like(r)
    for j in reversed(range(x.shape[1])):
        a = own*(h[:, j] > 0)
        delta = (own+diff)*(ref[:, j] > 0)-a
        da.addmm_(delta.T, x[:, j:j+1])
        if j:
            dr.addmm_(delta.T, h[:, j-1])
            own, diff = a @ r, delta @ r
    return da, dr


def check_delta(net, x, h, ref, error, grads):
    wi, r, o = net.parameters()
    v = torch.zeros_like(h[:, 0])
    for j in range(x.shape[1]):
        pre = v @ r.T + x[:, j:j+1] @ wi.T
        v = h[:, j]+(pre-pre.detach())*(ref[:, j] > 0)
    expected = torch.autograd.grad(v @ o.T, tuple(net.parameters()), error)
    for g, e in zip(grads, expected):
        torch.testing.assert_close(g, e, atol=2e-6, rtol=1e-4)


@torch.no_grad()
def denominator(arm, previous, reference, lr, t):
    """Use unedited Adam's second moment for this update."""
    net, opt, _ = arm
    ref, original, _ = reference
    for p, q, old in zip(net.parameters(), ref.parameters(), previous):
        v = original.state[q]['exp_avg_sq']
        denom = (v.sqrt() / (1-.999**(AGE+t))**.5).add_(1e-8)
        p.copy_(old).mul_(1-lr*.001).addcdiv_(opt.state[p]['exp_avg'], denom, value=-lr/(1-.9**(AGE+t)))


def paths(i, bank, actual, check=False):
    def make(a):
        return restore(i, bank['state'], bank['moments'][ARMS.index(a)])

    rng = torch.Generator().manual_seed(seed(i, 2))
    reference = make('N')
    runs = {(a, k): make(a) for a in ('cutF', 'cutS') for k in BRANCHES}
    saved = {}
    for t in range(1, 65):
        x, y = draw(rng)
        ref, output = forward(reference[0], x)
        lr = reference[1].param_groups[0]['lr']
        for (cut, k), arm in runs.items():
            net, opt, schedule = arm
            if k == 'V':
                continue
            if (k == 'early' and t > 8) or (k == 'late' and t <= 8):
                zoo.update(arm, x, y)
                continue
            h, z = forward(net, x)
            error, = torch.autograd.grad(cross_entropy(z, y), z)
            if k == 'P':
                grads = torch.autograd.grad(output, tuple(reference[0].parameters()), error, retain_graph=True)
            else:
                grads = torch.autograd.grad(z, tuple(net.parameters()), error)
                da, dr = gate_delta(net, x, h, ref, error)
                if t == 1:
                    assert not da.any() and not dr.any()
                grads = (grads[0]+da, grads[1]+dr, grads[2])
                if check and t in STOPS:
                    check_delta(net, x, h, ref, error, grads)
            for p, g in zip(net.parameters(), grads):
                p.grad = g
            opt.step()
            schedule.step()
        if check:
            prev = [p.detach().clone() for p in reference[0].parameters()]
        reference[1].zero_grad(set_to_none=True)
        cross_entropy(output, y).backward()
        reference[1].step()
        reference[2].step()
        if check:
            stock = zoo.flat(reference[0])
            denominator(reference, prev, reference, lr, t)
            np.testing.assert_array_equal(zoo.flat(reference[0]), stock)
        for cut in ('cutF', 'cutS'):
            arm = runs[cut, 'V']
            prev = [p.detach().clone() for p in arm[0].parameters()]
            zoo.update(arm, x, y)
            denominator(arm, prev, reference, lr, t)
        if t in TIMES:
            normal = actual[TIMES.index(t)]
            np.testing.assert_array_equal(zoo.flat(reference[0]), normal[0])
            for (cut, k), arm in runs.items():
                v = zoo.flat(arm[0])
                if t == 1 or (t <= 8 and k == 'late'):
                    np.testing.assert_array_equal(v, normal[ARMS.index(cut)])
                if t in STOPS:
                    saved[f'{t} {cut} {k}'] = v
    return saved


def evaluate(actual, saved):
    out = {}
    for t in STOPS:
        normal = actual[TIMES.index(t)]
        n = choice(normal[0])
        for a in ('cutF', 'cutS'):
            target = normal[ARMS.index(a)]
            end = choice(target)
            for k in BRANCHES:
                tag = f'{t} {a} {k}'
                v = saved[tag]
                out[tag] = np.array((*vector(normal[0]-v, normal[0]-target), *changes(n, end, choice(v))))
    return out


def collect(lo, hi):
    for i in range(lo, hi):
        actual = fetch('train', i)['actual']
        saved = paths(i, fetch('freeze', i), actual, check=i in (0, COUNT//2, COUNT-1))
        np.savez(CACHE / f'gates-{i}.npz', **evaluate(actual, saved))
        if (i+1) % 16 == 0:
            print('Gate check', i+1, flush=True)


def report():
    from report import alignment, bootstrap, row, transition
    rows = [fetch('gates', i) for i in range(COUNT)]
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    print('\nSecondary path substitutions. SHA256', digest(data))
    print('Contrast vs N. G uses unedited masks only in backward, P uses full unedited J, V uses '
          'unedited denominator. early/late use G only steps 1..8/9..64. All require actual N.')
    print('R sign, cosine, relSSE, rmsRatio, actual and substituted rates N to cut, exact recall, '
          'precision, F1, recall on new cut errors, fixes and damage.')
    b = bootstrap(COUNT)
    stats = {}
    for tag, x in data.items():
        v = (b @ x).T
        stats[tag] = (*alignment(v[:5]), *transition(v[5:])[:8])
        row(tag, *stats[tag])
    row('V-G F1 fast +64', stats['64 cutF V'][8]-stats['64 cutF G'][8])
