"""What redirects recurrent weights after a change in supervision?

Finding: research/findings/redirect.md
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256

import numpy as np
import torch
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc
from torch.nn.functional import cross_entropy

from az import field, response, teachers, zoo
from experiments.reversal import advance

SEEDS = range(864000, 864064)
STOPS = (1, 2, 4, 8, 16, 32, 64)
DOSES = (1., .125)
ARMS = 'XPJDHISKMLEB'
REC = slice(16, 272)
AGE = 4096


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def design():
    panels = []
    for seed in (864600, 864601):
        x = np.random.default_rng(seed).normal(size=(2**17, 10))
        y = teachers.labels(x)
        panels.append((x, np.eye(10)[y['N']]-np.eye(10)[y['Z']]))
    return panels, ndtri(qmc.Sobol(10, scramble=True, seed=864603).random_base2(14))


def forecast(job):
    seed, prefix, (panels, x) = job
    w, _, v = zoo.snapshot(prefix)
    model = field.unpack(w, 16, 10)
    g = np.mean([response.gradients(model, z, a[:, None])[0] for z, a in panels], 0)
    H, K = response.curvature(model, x)
    P = 1/(np.sqrt(v/(1-.999**AGE))+1e-8)
    s = response.scale(v, AGE)
    signs = np.random.default_rng(3270000+seed).choice([-1., 1.], len(w))
    matrices = np.stack([H, np.diag(np.diag(H)), H*signs*signs[:, None],
                         K*(P @ np.diag(H))/(P @ np.diag(K))])
    paths = []
    for A in matrices:
        values, basis = response.modes(A, s)
        factor = response.transfer(values, 16, AGE, STOPS)[:, 1]
        paths.append((factor*((s*g) @ basis)) @ basis.T*s)
    direct = response.transfer(np.zeros(1), 16, AGE, STOPS)[:, 1]*P*g
    return np.stack([*paths, direct]), matrices


def logits(net, x):
    return net[1](net[0](x[..., None])[1][0])


def adjoint(z, labels, dose):
    """Cross-entropy derivative from one network, usable with another's Jacobian."""
    x = z.detach().requires_grad_(True)
    loss = cross_entropy(x, labels['Z' if dose else 'N'])
    if 0 < dose < 1:
        loss = dose*loss+(1-dose)*cross_entropy(x, labels['N'])
    return torch.autograd.grad(loss, x)[0]


def pull(z, net, grad, keep=False):
    return torch.autograd.grad(z, tuple(net.parameters()), grad_outputs=grad, retain_graph=keep)


def step(state, grads):
    net, opt, clock = state
    for p, g in zip(net.parameters(), grads):
        p.grad = g
    opt.step()
    clock.step()


def vector(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach()


def split(v, tensors):
    return [x.view_as(p) for x, p in zip(v.split([p.numel() for p in tensors]), tensors)]


@torch.no_grad()
def match_length(net, old, target, native):
    dx = vector(net)-old-native
    size = torch.linalg.vector_norm(dx)
    if size > 0:
        change = dx*(torch.linalg.vector_norm(target-native)/size-1.)
        for p, v in zip(net.parameters(), split(change, tuple(net.parameters()))):
            p.add_(v)


def train(job, audit=False):
    seed, root, rng, matrices = job
    state = deepcopy(root)
    arms = {(d, k): deepcopy(root) for d in DOSES for k in ARMS}
    if audit:
        controls = [deepcopy(root) for _ in 'NZ']
    curves = torch.as_tensor(matrices).float()
    saved, ordinary = [], []
    for t in range(1, STOPS[-1]+1):
        x = torch.randn(1024, 10, generator=rng)
        y = teachers.batch(x)
        net = state[0]
        z = logits(net, x)
        start = vector(net)
        native = pull(z, net, adjoint(z, y, 0), True)
        adjust = []
        for d in DOSES:
            source = adjoint(z, y, d)
            direct = pull(z, net, source, True)
            for k in ARMS:
                branch = arms[d, k]
                q = branch[0]
                if k in 'HISK':
                    change = curves['HISK'.index(k)] @ (vector(q)-start)
                    g = [a+b for a, b in zip(direct, split(change, direct))]
                elif k in 'DM':
                    g = direct
                elif k == 'P':
                    with torch.no_grad():
                        own = logits(q, x)
                    g = pull(z, net, adjoint(own, y, d), True)
                else:
                    own = logits(q, x)
                    feedback = k == 'X' or (k == 'L' and t > 8) or (k == 'E' and t <= 8)
                    g = pull(own, q, adjoint(own, y, d) if feedback else source)
                if k in 'XMB':
                    before = vector(q)
                step(branch, g)
                if k == 'X':
                    target = vector(q)-before
                if k in 'MB':
                    adjust.append((q, before, target))
        step(state, native)
        native_step = vector(net)-start
        for q, old, target in adjust:
            match_length(q, old, target, native_step)
        if audit:
            for key, control, trial in zip('NZ', controls, (state, arms[1., 'X'])):
                zoo.update(control, x, y[key])
                np.testing.assert_array_equal(zoo.snapshot(control), zoo.snapshot(trial))
            if t == 1:
                for (d, k), (q, _, _) in arms.items():
                    np.testing.assert_array_equal(vector(q), vector(arms[d, 'X'][0]))
        if t in STOPS:
            ordinary.append(zoo.flat(net))
            saved.append(np.stack([[zoo.flat(arms[d, k][0])-ordinary[-1] for k in ARMS] for d in DOSES]))
    return np.stack(saved, 1), np.stack(ordinary)


def repeat(job):
    seed, root = job
    rng = torch.Generator().manual_seed(seed+2000000)
    branches = [deepcopy(root) for _ in 'NZ']
    moves = []
    for t in range(1, STOPS[-1]+1):
        x = torch.randn(1024, 10, generator=rng)
        labels = teachers.batch(x)
        for branch, key in zip(branches, 'NZ'):
            zoo.update(branch, x, labels[key])
        if t in STOPS:
            moves.append(zoo.flat(branches[1][0])-zoo.flat(branches[0][0]))
    return np.stack(moves)


def decisions(job):
    w, changes, (x, y) = job
    batch = np.arange(len(x))

    def evaluate(theta):
        model = field.unpack(theta, 16, 10)
        z = advance(model, np.zeros((len(x), 16)), x) @ model.Wo.T
        winner = z.argmax(1)
        gap = z[batch, y['N']]-z[batch, y['Z']]
        return winner, [(winner == y['N']).mean(), (winner == y['Z']).mean(), gap.mean(),
                        np.sign(gap).mean(), (logsumexp(z, axis=1)-z[batch, y['N']]).mean()]

    ordinary = evaluate(w)[0]
    c, vals = zip(*(evaluate(w+delta) for delta in changes))
    changed = c[0] != ordinary
    same = np.stack(c) == c[0]
    return np.column_stack([vals, same.mean(1), (same & changed).mean(1), (np.stack(c) != ordinary).mean(1)])


def interval(x):
    a, b = np.quantile(x[1:], [.025, .975])
    return f'{x[0]:.5f}[{a:.5f},{b:.5f}]'


def report(f, changes, native, other):
    n = len(changes)
    b = np.random.default_rng(864620).integers(n, size=(20000, n))
    weights = np.vstack([np.ones(n), [np.bincount(row, minlength=n) for row in b]])/n

    def avg(x):
        return weights @ x.reshape(n, -1).mean(1)

    def hit(x, y):
        return .5+.5*np.sign(x)*np.sign(y)

    print('Pointwise 95% percentile intervals, bootstrap starts 20000 times, seed 864620.')
    print('All signs and reversals on the 256 recurrent connections. Ties worth half on signs.')
    print('The initial direction includes the inherited Adam multiplier. Top groups use that scaling.')
    print('Relative squared error and cosine pool all 432 weights.')
    x = np.vstack([np.random.default_rng(s).normal(size=(8192, 10)) for s in (864630, 864631)])
    panel = x, teachers.labels(x)
    print('Decisions on 2 x 8192 examples with seeds 864630 and 864631.')
    for j, dose in enumerate(DOSES):
        for t, horizon in enumerate(STOPS):
            print('Dose', dose, 'updates', horizon)
            target = changes[:, j, t, 0]
            truth = target[:, REC]
            pred, initial = f[:, 0, t, REC], f[:, -1, t, REC]
            rev = pred*initial < 0
            opposite = truth*initial < 0
            print('Reversal rate, forecast and observed', interval(avg(rev)), interval(avg(opposite)))
            assess = horizon in (16, 64)
            if assess:
                print('Energy ratio, forecast to observed over all weights', interval(avg(f[:, 0, t]**2*dose**2)/avg(target**2)))
                print('Share of squared recurrent movement reversed', interval(avg(truth**2*opposite)/avg(truth**2)))
                print('Correct among predicted reversals', interval(avg(hit(pred, truth)*rev)/avg(rev)))
                for key, value in [('opposing', -pred*initial), ('aligned', pred*initial),
                                   ('initial size', abs(initial)), ('forecast size', abs(pred))]:
                    ix = np.arange(n)[:, None], np.argsort(value)[:, -16:]
                    print('Top 16', key, 'reversed', interval(avg(opposite[ix])),
                          'energy', interval(avg(truth[ix]**2)/avg(truth**2)/16))
            arms = dict(zip(ARMS, changes[:, j, t].swapaxes(0, 1)))
            if assess:
                print('arm N-acc Z-acc gap preference CE-N same-X exact-changes moved recall precision')
                rows = [np.vstack([v, np.zeros(432)]) for v in changes[:, j, t]]
                with ThreadPoolExecutor(2) as pool:
                    scores = np.stack(list(pool.map(decisions, [(w, v, panel) for w, v in zip(native[:, t], rows)])))
                accuracy = {}
                moved = weights @ scores[:, 0, 7]
                for k, key in enumerate(ARMS+'N'):
                    u = weights @ scores[:, k]
                    exact = u[:, 6]
                    rec = exact/moved
                    if key != 'N':
                        prec = exact/u[:, 7]
                        accuracy[key] = rec, prec, 2*exact/(moved+u[:, 7])
                    print(key, *u[0].round(5), interval(rec), '-' if key == 'N' else interval(prec))
                for a, b in [('P', 'J'), ('H', 'K')]:
                    print(a+' minus '+b, 'recall precision F1',
                          *(interval(i-k) for i, k in zip(accuracy[a], accuracy[b])))
            for k, value in zip('HISKF', f[:, :, t].swapaxes(0, 1)):
                arms['forecast-'+k] = dose*value
            if dose == 1:
                arms['repeat'] = other[:, t]
            signs, induced = {}, {}
            print('arm sign-vs-X follows-forecast-on-calls cosine relative-squared-error')
            for key, v in arms.items():
                sign = signs[key] = avg(hit(v[:, REC], truth))
                selected = '-'
                if assess:
                    induced[key] = avg(hit(v[:, REC], pred)*rev)/avg(rev)
                    selected = interval(induced[key])
                a, b0, c = [avg(u) for u in (v*v, v*target, target*target)]
                print(key, interval(sign), selected, interval(b0/np.sqrt(a*c)), interval((a-2*b0+c)/c))
            if assess:
                for u, v in [('forecast-H', 'forecast-F'), ('P', 'J'), ('P', 'D'), ('P', 'B'), ('P', 'M'),
                             ('H', 'I'), ('H', 'S'), ('H', 'K'), ('L', 'E'), ('forecast-H', 'forecast-K')]:
                    print(u+' minus '+v, 'sign', interval(signs[u]-signs[v]),
                          'on calls', interval(induced[u]-induced[v]))


def header(start, predictions):
    print('ARC d=16 n=10. Seeds', SEEDS, 'data +1000000, repeat +2000000, CPU FP32 batch 1024.')
    print('Gradient panels 2 x 131072 iid seeds 864600/1, Sobol 16384 seed 864603. FP64 forecasts.')
    print('X full, P probabilities, J derivatives, D direct, H full matrix, I diagonal, S scrambled,')
    print('K uniform, M and B length controls for D and J, L late and E early probability feedback.')
    print('Prefix and predictions SHA256', digest(start), digest(predictions), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    jobs = [(s, zoo.initialize(s)) for s in SEEDS]
    panels = design()
    with ThreadPoolExecutor(2) as pool:
        roots, rngs = zip(*pool.map(zoo.prefix, jobs))
        paths, matrices = zip(*pool.map(forecast, [(s, v, panels) for s, v in zip(SEEDS, roots)]))
        f = np.stack(paths)
        header(np.stack(list(map(zoo.snapshot, roots))), f)
        runs = list(zip(SEEDS, roots, rngs, matrices))
        a, w = zip(train(runs[0], audit=True), *pool.map(train, runs[1:]))
        y, native = np.stack(a), np.stack(w)
        other = np.stack(list(pool.map(repeat, zip(SEEDS, roots))))
    print('Training and repeat SHA256', digest(y), digest(other))
    report(f, y, native, other)
