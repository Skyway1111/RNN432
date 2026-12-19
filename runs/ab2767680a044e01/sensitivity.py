"""Exploratory precision and dose control after seeing the FP32 results."""
import argparse
import resource
import time

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from az import response, zoo
from experiment import CACHE, COUNT, digest, draw, fetch, prefix, restore
from gates import check_delta, forward, gate_delta
from measure import choice, panel
from modes import AGE, ARMS, predict
from report import PANEL, bootstrap, row

TIMES = (4, 64, 256)
NAMES = ('F', 'S', 'tinyF', 'tinyS')
PAIRED = ('tinyF', 'tinyS', 'ulp32')
DOSE = 4096


def start(i, bank, m):
    w, _, v = bank['state']
    net, opt, clock = restore(i, bank['state'], m)
    net.double()
    first, second = torch.from_numpy(m), torch.from_numpy(v)
    for p, a, b in zip(net.parameters(), first.split([16, 256, 160]), second.split([16, 256, 160])):
        opt.state[p]['exp_avg'] = a.reshape_as(p).clone()
        opt.state[p]['exp_avg_sq'] = b.reshape_as(p).clone()
    state = net, opt, clock
    np.testing.assert_array_equal(zoo.snapshot(state), np.stack([w, m, v]))
    return state


def update(arm, x, y, ref, fixed, check):
    net, opt, clock = arm
    opt.zero_grad(set_to_none=True)
    h, logits = forward(net, x)
    loss = cross_entropy(logits, y)
    if fixed:
        error, = torch.autograd.grad(loss, logits, retain_graph=True)
    loss.backward()
    if fixed:
        da, dr = gate_delta(net, x, h, ref, error)
        a, r, o = net.parameters()
        a.grad.add_(da)
        r.grad.add_(dr)
        if check:
            check_delta(net, x, h, ref, error, [a.grad, r.grad, o.grad])
    opt.step()
    clock.step()
    return h


def trial(i, bank, check=False, paired=False):
    _, m, v = bank['state']
    s = response.scale(v, AGE)
    edits = {a: bank['moments'][ARMS.index('cut'+a)] for a in 'FS'}
    edits.update({'tiny'+a: m+(edits[a]-m)/DOSE for a in 'FS'})
    edits['ulp32'] = np.nextafter(m.astype('f'), np.float32(0)).astype(float)
    edits['ulp64'] = np.nextafter(m, 0.)
    names = PAIRED if paired else NAMES
    if paired:
        edits = {a: edits[a] for a in names}
    edits.update({'G'+a: edits[a] for a in names})

    def initial(e):
        return restore(i, bank['state'], e) if paired else start(i, bank, e)

    natural = initial(m)
    arms = {a: initial(e) for a, e in edits.items()}
    rng = torch.Generator().manual_seed(1819007 if i < 0 else 1806000+i)
    first = dict.fromkeys(arms, 257)
    out = {}
    if check:
        stock = initial(m)
    for t in range(1, 257):
        x, y = draw(rng)
        if not paired:
            x = x.double()
        ref = update(natural, x, y, None, False, False)
        if check:
            zoo.update(stock, x, y)
            np.testing.assert_array_equal(zoo.snapshot(stock), zoo.snapshot(natural))
        for a, arm in arms.items():
            h = update(arm, x, y, ref, a.startswith('G'), check and t in TIMES)
            if first[a] == 257 and not torch.equal(h > 0, ref > 0):
                first[a] = t
        for a in names:
            if first[a] == t:
                assert first['G'+a] == t
                base = zoo.flat(natural[0])
                u, g = [zoo.flat(arms[k][0]) for k in (a, 'G'+a)]
                out['jump '+a] = np.array([np.linalg.norm((u-g)/s), np.linalg.norm((base-g)/s)])
        if t in TIMES:
            base = zoo.flat(natural[0])
            n = choice(base)
            y_test = panel()[1]
            for a, arm in arms.items():
                w = zoo.flat(arm[0])
                d = (base-w)/s
                pred = choice(w)
                out[f'{t} {a}'] = np.array([d @ d, (pred != n).sum(), (pred == y_test).sum()-(n == y_test).sum()])
    for a in names:
        out.setdefault('jump '+a, np.zeros(2))
    for a, t in first.items():
        out['first '+a] = np.array([t, t <= 4, t <= 64, t <= 256], dtype=float)
    return out


@np.errstate(divide="ignore", invalid="ignore")
def report(n):
    rows = [fetch('sensitivity', i) for i in range(n)]
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    print('\nExploratory check after the FP32 outcomes. SHA256', digest(data))
    print('First', n, 'previous starts, same state cast to FP64. All updates FP64, shared fresh '
          'Torch Gaussian streams 1806000+i drawn in FP32 then cast. Old choice panels and bootstrap.')
    print('F,S remove one component. tiny = 1/4096 dose. G fixes unedited backward ReLU masks only. '
          'ulp32,ulp64 move each m entry one respective spacing toward zero, then run in double.')
    print('First mismatch in forward ReLU masks on an update batch, 257 for none. '
          'Median step, cumulative fractions at +4 +64 +256.')
    w = bootstrap(n)
    for a in (*NAMES, 'ulp32', 'ulp64'):
        x = data['first '+a]
        row(a+' '+str(np.median(x[:, 0])), *(w @ x[:, 1:]).T)
    print('At first mismatch: median ||natural-cut minus G-cut|| / ||unedited minus G-cut|| '
          'in Adam distance after this one step. Counts with nonzero denominator.')
    for a in NAMES:
        d, z = data['jump '+a].T
        print(a, np.median(d[z>0]/z[z>0]), np.count_nonzero(z))
    print('RMS Adam distance from unedited, answer disagreement rate, accuracy minus unedited.')
    for t in TIMES:
        rows = {key.split()[1]: (w @ x).T for key, x in data.items() if key.startswith(str(t)+' ')}
        for a, (z, moved, acc) in rows.items():
            row(f'{t} {a}', np.sqrt(z), moved/PANEL, acc/PANEL)
        f, g = (rows[p+'F'][1]/rows[p+'S'][1] for p in ('', 'G'))
        row(str(t)+' F/S disagreement ratios natural G difference', f, g, g-f)
        for a in 'FS':
            small, whole, cut = rows['tiny'+a], rows[a], rows['Gtiny'+a]
            row(str(t)+' '+a+' tiny/full rate, Gtiny/tiny rate, RMS amplification natural and G',
                small[1]/whole[1], cut[1]/small[1], DOSE*np.sqrt(small[0]/whole[0]),
                DOSE*np.sqrt(cut[0]/rows['G'+a][0]))


def paired_report(n):
    rows = [fetch('paired', i) for i in range(n)]
    double = [fetch('sensitivity', i) for i in range(n)]
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    print('Same-stream FP32 control after seeing FP64. SHA256', digest(data))
    print(n, 'starts. +6000 draws as in doubles. FP32, FP64 fractions with a forward-mask '
          'mismatch through t, FP32 disagreement rate, FP64 rate, paired rate difference, '
          'FP32 rate when backward masks come from N, raw changes in that last arm.')
    w = bootstrap(n)
    for j, t in enumerate(TIMES, 1):
        for a in PAIRED:
            key = f'{t} {a}'
            h = 'first '+a
            gate = data[f'{t} G'+a][:, 1]
            mask = data[h][:, j]
            other = np.array([r[h][j] for r in double])
            f32 = w @ data[key][:, 1]/PANEL
            f64 = w @ np.array([r[key][1] for r in double])/PANEL
            row(key+' (G count '+str(int(gate.sum()))+')', w @ mask, w @ other,
                f32, f64, f32-f64, w @ gate/PANEL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('check', 'collect', 'report', 'all'))
    parser.add_argument('lo', nargs='?', type=int, default=0)
    parser.add_argument('hi', nargs='?', type=int, default=COUNT)
    parser.add_argument('--paired', action='store_true', help='same streams in FP32')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    table = 'paired' if args.paired else 'sensitivity'
    dtype = 'FP32' if args.paired else 'FP64'
    if args.step in ('check', 'all'):
        b = predict(-1, zoo.snapshot(prefix(-1)))
        start = time.process_time()
        digest(trial(-1, b, True, args.paired))
        print(dtype, 'dev transfer, untouched stock replay, autograd and first gate checks pass. CPU s',
              time.process_time()-start, flush=True)
    if args.step in ('collect', 'all'):
        start = time.process_time()
        for i in range(args.lo, args.hi):
            result = trial(i, fetch('freeze', i), check=i in (0, COUNT//2, COUNT-1), paired=args.paired)
            digest(result)
            np.savez(CACHE/f'{table}-{i}.npz', **result)
            if (i+1) % 16 == 0:
                print(dtype, i+1, 'block CPU s', time.process_time()-start, flush=True)
    if args.step in ('report', 'all'):
        (paired_report if args.paired else report)(args.hi)
        for i in (0, args.hi-1):
            assert digest(trial(i, fetch('freeze', i), True, args.paired)) == digest(fetch(table, i))
            print('Exact', dtype, 'replay', 1800000+i, flush=True)
    print('CPU seconds, peak KiB', time.process_time(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main()
