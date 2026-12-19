"""Run from the repository root with the protocol interpreter, PYTHONPATH=. and CUDA hidden."""
import argparse
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import resource
import time

import numpy as np
import scipy
import torch

from az import field, response, zoo
from modes import AGE, ARMS, DIM, RATES, TIMES, predict

COUNT = 128
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / '.cache'
REPEAT = ('N', 'Z', 'cutF', 'cutS')
EXTEND = ARMS[:6]


def seed(i, stream):
    return 1819000+stream if i == -1 else 1800000+stream*1000+i


def draw(rng):
    x = torch.randn(1024, 10, generator=rng)
    return x, x.sort(dim=1, stable=True).indices[:, -2]


def prefix(i):
    root = zoo.training(zoo.initialize(seed(i, 0)))
    rng = torch.Generator().manual_seed(seed(i, 1))
    for _ in range(AGE):
        zoo.update(root, *draw(rng))
    return root


@torch.no_grad()
def restore(i, state, momentum):
    net, opt, schedule = zoo.training(zoo.initialize(seed(i, 0)))
    schedule.last_epoch = AGE
    opt.param_groups[0]['lr'] = schedule.base_lrs[0]*schedule.lr_lambdas[0](AGE)
    saved = torch.tensor(np.stack([state[0], momentum, state[2]]), dtype=torch.float32)
    for p, row in zip(net.parameters(), saved.split([16, 256, 160], dim=1)):
        w, m, v = row.reshape(3, *p.shape)
        p.copy_(w)
        opt.state[p] = dict(step=torch.tensor(float(AGE)), exp_avg=m.clone(), exp_avg_sq=v.clone())
    return net, opt, schedule


def logits(net, x):
    return net[1](net[0](x[..., None])[1][0])


def copy_step(arm, x, target):
    net, opt, schedule = arm
    opt.zero_grad(set_to_none=True)
    out = logits(net, x)
    out.backward((out.detach().softmax(1)-target)/len(x))
    opt.step()
    schedule.step()


def train(i, bank, audit=None):
    state, m = bank['state'], bank['moments']
    teacher = restore(i, state, state[1])[0]
    saved = {}
    for key, names, offset in [('actual', ARMS, 2), ('repeat', REPEAT, 3)]:
        arms = {a: restore(i, state, m[ARMS.index(a)]) for a in names}
        rng = torch.Generator().manual_seed(seed(i, offset))
        if audit is not None:
            reference = deepcopy(audit)
            for a, arm in arms.items():
                old = zoo.snapshot(arm)
                np.testing.assert_array_equal(old[[0, 2]], state[[0, 2]])
                np.testing.assert_array_equal(old[1], m[ARMS.index(a)].astype(np.float32))
        path = []
        for t in range(1, 257 if key == 'actual' else 65):
            x, y = draw(rng)
            if key == 'actual' and t <= 64:
                with torch.no_grad():
                    target = logits(teacher, x).softmax(1)
            for a, arm in arms.items():
                if audit is not None and t <= 64:
                    np.testing.assert_allclose(arm[1].param_groups[0]['lr'], RATES[t-1], rtol=1e-14)
                if a.startswith('D') or a == 'C':
                    copy_step(arm, x, target)
                else:
                    zoo.update(arm, x, y)
            if audit is not None:
                zoo.update(reference, x, y)
                np.testing.assert_array_equal(zoo.snapshot(arms['N']), zoo.snapshot(reference))
            if t in TIMES:
                path.append(np.stack([zoo.flat(arm[0]) for arm in arms.values()]))
            if t == 64 and key == 'actual':
                arms = {a: arms[a] for a in EXTEND}
        saved[key] = np.stack(path)
        if key == 'actual':
            saved['late'] = np.stack([zoo.flat(arm[0]) for arm in arms.values()])
    return saved


def check_curvature(state):
    x = torch.randn(7, 10, generator=torch.Generator().manual_seed(1819005), dtype=torch.float64)
    w = torch.tensor(state[0])

    def f(z):
        a, r, o = z.split([16, 256, 160])
        h = torch.zeros((len(x), 16), dtype=z.dtype)
        for j in x.T:
            h = torch.relu(h @ r.reshape(16, 16).T + j[:, None]*a)
        return h @ o.reshape(10, 16).T

    J = torch.autograd.functional.jacobian(f, w)
    H, K = response.curvature(field.unpack(state[0], 16, 10), x.numpy())
    for p, expected in [(f(w).softmax(1), H), (torch.full_like(f(w), .1), K)]:
        C = torch.diag_embed(p)-p[:, None, :]*p[:, :, None]
        ref = (J.transpose(1, 2) @ C @ J).mean(0).numpy()
        np.testing.assert_allclose(expected, ref, atol=3e-12, rtol=1e-10)
    print('FP64 autograd J and full class-covariance contraction agree for H,K.')


def check():
    i = -1
    start = time.process_time()
    root = prefix(i)
    a = time.process_time()
    state = zoo.snapshot(root)
    assert state.shape == (3, DIM)
    check_curvature(state)
    bank = predict(i, state, check=True)
    b = time.process_time()
    trial = train(i, bank, audit=root)
    c = time.process_time()
    for v in (*bank.values(), *trial.values()):
        assert np.isfinite(v).all()
    print('Dev 1819000. Projectors, matched norms, scalar vs matrix response, all clocks,')
    print('restored stock trajectory bitwise vs uninterrupted N on both streams passed.')
    print('Pilot CPU seconds prefix, checked forecast, audited suffix', a-start, b-a, c-b)
    return bank, trial


def digest(data):
    h = sha256()
    for k, v in sorted(data.items()):
        assert np.isfinite(v).all()
        h.update(k.encode())
        h.update(str(v.shape).encode())
        h.update(np.ascontiguousarray(v))
    return h.hexdigest()


def fetch(phase, i):
    with np.load(CACHE / f'{phase}-{i}.npz') as data:
        return dict(data)


def acquire(phase, lo, hi):
    start = time.process_time()
    for i in range(lo, hi):
        data = predict(i, zoo.snapshot(prefix(i))) if phase == 'freeze' else train(i, fetch('freeze', i))
        digest(data)
        np.savez(CACHE / f'{phase}-{i}.npz', **data)
        if (i+1) % 8 == 0 or i+1 == hi:
            print(phase, i+1, 'CPU s since this block began', round(time.process_time()-start, 2), flush=True)


def fingerprint(phase):
    fingerprints = [digest(fetch(phase, i)) for i in range(COUNT)]
    print(phase, 'SHA256', sha256(''.join(fingerprints).encode()).hexdigest(), flush=True)


def replay():
    import audit
    import gates
    for i in (0, COUNT//2, COUNT-1):
        root = prefix(i)
        bank = predict(i, zoo.snapshot(root), check=True)
        assert digest(bank) == digest(fetch('freeze', i))
        trial = train(i, bank, audit=root)
        assert digest(trial) == digest(fetch('train', i))
        path = gates.paths(i, bank, trial['actual'], check=True)
        assert digest(gates.evaluate(trial['actual'], path)) == digest(fetch('gates', i))
        split = audit.split(bank)
        assert digest(split) == digest(fetch('audit0', i))
        aux = audit.controls(i, bank, split, trial)
        aux['counts'] = np.stack([audit.recount(bank, trial, x) for x in audit.shared()])
        assert digest(aux) == digest(fetch('audit', i))
        print('Replayed prefix, forecasts, 19 arms, repeat, gate and robustness checks exactly, seed',
              1800000+i, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('check', 'freeze', 'audit0', 'train', 'gates', 'audit',
                                          'score', 'replay', 'all'))
    parser.add_argument('lo', type=int, default=0, nargs='?')
    parser.add_argument('hi', type=int, default=COUNT, nargs='?')
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    CACHE.mkdir(exist_ok=True)
    print('NumPy', np.__version__, 'SciPy', scipy.__version__, 'Torch', torch.__version__, 'CPU FP32 stock')
    if args.phase in ('all', 'check'):
        from gates import evaluate, paths
        from measure import scores
        bank, trial = check()
        start = time.process_time()
        saved = paths(-1, bank, trial['actual'], check=True)
        digest(evaluate(trial['actual'], saved))
        print('Checked backward substitutions vs autograd, denominator and matched steps. CPU s',
              time.process_time()-start, flush=True)
        start = time.process_time()
        stats = scores(bank, bank, trial)
        digest(stats)
        print('Development scoring CPU s', time.process_time()-start, flush=True)
        import audit
        start = time.process_time()
        alt = audit.split(bank)
        digest(audit.controls(-1, bank, alt, trial))
        np.testing.assert_array_equal(audit.recount(bank, trial, audit.shared()[0]), audit.reference(stats))
        print('Development independent curvature, controls and NumPy recount CPU s',
              time.process_time()-start, flush=True)
    for stage in ('freeze', 'audit0', 'train', 'gates', 'audit'):
        if args.phase in ('all', stage):
            if stage in ('audit0', 'audit'):
                import audit
                audit.collect(stage, args.lo, args.hi)
            elif stage == 'gates':
                import gates
                gates.collect(args.lo, args.hi)
            else:
                acquire(stage, args.lo, args.hi)
            if args.hi == COUNT and stage in ('freeze', 'audit0', 'train'):
                fingerprint(stage)
    if args.phase in ('all', 'score'):
        import audit
        import gates
        from measure import run
        run()
        gates.report()
        audit.report()
    if args.phase in ('all', 'replay'):
        replay()
    print('CPU seconds, peak KiB', time.process_time(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main()
