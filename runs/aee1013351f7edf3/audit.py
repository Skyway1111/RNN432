"""Rebuild the primary intervention independently with torch and az.model.logits."""
import sys
import numpy as np
import torch as th

from az.field import unpack
from az.model import logits
from az.zoo import checkpoint
from exchange import ARMS, CUT, END, KEYS, POST, ROOT, ranks
from fit import setup
from panel import Evaluation, forward


def primary(x):
    i = th.arange(len(x))
    val, order = x.sort(dim=1, descending=True)
    a, b, c = order[:, :3].T
    m, s, t = th.special.ndtr(val[:, :3]).T
    left, right = th.special.ndtri((7*t+m)/8), th.special.ndtri((t+7*m)/8)
    xs, ii = [], []
    for swap in (False, True):
        for level in (left, right):
            v = x.clone()
            v[i, b] = level
            if swap:
                v[i, a], v[i, c] = x[i, c], x[i, a]
            assert th.equal(v.argsort(1, descending=True)[:, 1], b)
            xs.append(v)
            ii.append((c, a) if swap else (a, c))
    return xs, ii, (a, b, c), (m, s, t)


def independent(weights, n, offset):
    x = th.tensor(np.random.Generator(np.random.PCG64(875100+offset)).standard_normal((n, 10)))
    xs, ii, (a, b, c), (m, s, t) = primary(x)
    w = [unpack(v.astype(float), 16, 10) for v in weights]
    def batched(u):
        return logits(w, u.expand(len(w), -1, -1))
    i = th.arange(n)
    diffs = []
    for u, (p, q) in zip(xs, ii):
        z = batched(u)
        diffs.append(z[:, i, p]-z[:, i, q])
    all_d = th.stack(diffs).view(2,2,len(w),n)
    d = all_d.diff(dim=1).mean((0,1,3))
    p = (1.*(all_d>0)+.5*(all_d==0)).double().diff(dim=1).mean((0,1,3))
    z = batched(x)
    acc = (z.argmax(-1)==b).double().mean(1)
    r = 1/(1+s/(8*(1-m)))
    v = 1/(1+8*(1-s)/t)
    f = ((z[:, i, b]-z[:, i, a])*r + (z[:, i, b]-z[:, i, c])*v).mean(1)
    return dict(D=d.numpy(), P=p.numpy(), accuracy=acc.numpy(), F=f.numpy())


def verify_math():
    p = Evaluation.make(4096)
    x, ix, target = p.x, p.rank, p.teacher
    i = np.arange(len(x))
    lo, left, hi, right = p.fixed[0]
    assert np.array_equal(lo.argsort(1), hi.argsort(1)) and np.array_equal(left.argsort(1), right.argsort(1))
    L, H = ranks(lo)[1], ranks(hi)[1]
    teacher = np.log(H[:,0]/H[:,2])-np.log(L[:,0]/L[:,2])
    assert (teacher < 0).all() and (L[:,0]-L[:,2]>H[:,0]-H[:,2]).all()
    # Additive and order-only logits must have zero orientation-averaged movement.
    coef = np.random.default_rng(875091).normal(size=(10, 10))
    arrays, a, b = p.fixed
    add = np.sin(arrays) @ coef
    order_scores = arrays.argsort(-1).argsort(-1) @ coef
    for scores in [add, order_scores]:
        gap = (scores[np.arange(4)[:,None], i, a]-scores[np.arange(4)[:,None],i,b])
        assert abs((gap[2:]-gap[:2]).sum(0)).max()<1e-12
    low, _, high, _ = p.record[0]
    assert np.array_equal(low, x)
    h = ranks(high)[1]
    assert np.max(abs((h[:,1]-h[:,2])-(target[:,0]-target[:,1])+h[:,0]+target[:,2]))<1e-14
    log_effect = np.log(h[:,1]/h[:,2])-np.log(target[:,0]/target[:,1])
    assert (log_effect<0).all()
    print('Teacher panel D_E D_X H/L log-effect, max H/L effect',
          teacher.mean(), -teacher.mean(), np.average(log_effect, weights=target[:,0]), log_effect.max())
    print('Additive and rank-only D residual <1e-12. H/L target identity <1e-14')
    models = [checkpoint(s, 2**24) for s in range(4)]
    from az.field import pack
    weights = np.stack([pack(w) for w in models])
    results = independent(weights, len(x), 0)
    worst = 0
    for j, w in enumerate(weights):
        counts = p.score(w, extra=True)[0]
        for k in results:
            worst = max(worst, abs(counts[k]-results[k][j]))
    print('Independent decision recount on development models max error', worst)
    assert worst < 1e-11
    # Positive hidden rescaling and permutation leave the decision function unchanged.
    r = np.random.default_rng(875092)
    wi, wh, wo = models[0]
    perm, scale = r.permutation(16), np.exp(r.uniform(-2,2,16))
    w1 = pack([wi[perm]*scale, wh[np.ix_(perm, perm)]*scale[:,None]/scale, wo[:,perm]/scale])
    np.testing.assert_allclose(forward(weights[0], x), forward(w1, x), atol=2e-12)
    test = p.score(weights[0], extra=True)[0]
    alt = p.score(w1, extra=True)[0]
    print('Gauge check over', len(test), 'metrics max error', max(abs(test[k]-alt[k]) for k in test))
    assert max(abs(test[k]-alt[k]) for k in test)<1e-11


def audit():
    with np.load(ROOT/'weights.npz') as f:
        all_w, seeds = f['weights'], f['seeds']
        assert f['keys'].tolist()==[a+str(t) for a,t in KEYS]
        assert np.isfinite(f['health']).all()
        if 'hard' in f:
            assert np.isfinite(f['hard']).all()
    with np.load(ROOT/'metrics.npz') as file:
        score = dict(file)
    for offset in (0, 10):
        worst, entries = 0, 0
        for t, arms in [(CUT,ARMS), (END,POST)]:
            for arm in arms:
                for start in range(0, len(seeds), 4):
                    weights = all_w[start:start+4, KEYS.index((arm,t))]
                    counts = independent(weights, 16384, offset)
                    for name, values in counts.items():
                        prior = score[f'{arm}.{t}.{offset}.{name}'][start:start+4]
                        worst = max(worst, abs(prior-values).max())
                        entries += len(prior)
        print(f'Independent Torch recount offset={offset}: {entries} D,P,accuracy,F cells, max error {worst:.3g}')
        assert worst < 1e-10


if __name__ == '__main__':
    setup()
    verify_math()
    if 'full' in sys.argv:
        audit()
