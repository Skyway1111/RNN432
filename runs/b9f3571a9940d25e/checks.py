"""Independent CDF, source geometry and stock AdamW checks on archive or pilot starts."""
import sys
import numpy as np
import scipy
from scipy.special import ndtr
import torch as th

from az import zoo
from az.field import pack, terms
from core import CELLS, BATCH, Group, base, generator, rate, setup, state, targets, update


def labels(x):
    order = x.argsort(axis=1, kind='stable')[:, ::-1]
    i, y, j = order[:, :3].T
    quant = ndtr(np.take_along_axis(x, order[:, :4], axis=1))
    v = quant[:, 3] if x.shape[1] > 3 else 0
    return y, np.where(quant[:, 0]+quant[:, 2] < 1+v, i, j)


def source_check(n):
    eye = th.eye(n, dtype=th.double)
    x = th.randn(65536, n, dtype=th.double, generator=generator(3453))
    a, b = generator(1), generator(2)
    r = targets(x, eye, a, b, None)
    s = targets(-x, eye, a, b, None)
    y, z = labels(x.numpy())
    yr, zr = labels(-x.numpy())
    assert (y != z).all() and (yr != zr).all()
    for t, native, wrong in ((r,y,z),(s,yr,zr)):
        np.testing.assert_array_equal(t['HY'], native)
        np.testing.assert_array_equal(t['HZ'], wrong)
    ey, ez = (eye[y]+eye[yr])*.5, (eye[z]+eye[zr])*.5
    near = lambda a, b: th.testing.assert_close(a, b, rtol=0, atol=1e-14)
    diff, common = (ey-ez)*.5, (ey+ez)*.5-1/n
    near(r['AY'], ey-1/n)
    near(r['AZ'], ez-1/n)
    for k in 'BX':
        near(r[k+'Y'], diff)
        near(r[k+'Z'], -diff)
    for k in 'OU':
        delta = (r[k+'Y']-r[k+'Z'])*.5
        match = (r[k+'Y']+r[k+'Z'])*.5
        near(delta, diff)
        near(match.norm(dim=1), common.norm(dim=1))
        near((match*delta).sum(1), th.zeros(len(x), dtype=x.dtype))
        near(r[k+'Y'].norm(dim=1), (ey-1/n).norm(dim=1))
        near(r[k+'Z'].norm(dim=1), (ez-1/n).norm(dim=1))
    near(r['OY']+s['OY'], 2*diff)
    if n == 3:
        near(ey, eye[y])
        near(ez, eye[z])
        nearest = x.abs().argmax(1)
        sign = x.gather(1, nearest[:, None]).sign()
        near(r['OY']-diff, -sign*(1/n-eye[nearest])/2)
    else:
        near(r['EY'], ey)
        near(r['EZ'], ez)
        near(r['OY']-diff, (.6**.5)*(eye[y]+eye[z]-eye[yr]-eye[zr])/4)
        assert ((r['KY'] == r['HY']) == (r['KZ'] == r['HZ'])).all()
        assert ((r['KY'] == r['HY']) | (r['KY'] == s['HY'])).all()
        assert ((r['KZ'] == r['HZ']) | (r['KZ'] == s['HZ'])).all()
        assert (r['KY'] != r['KZ']).all()
        for label, hard in zip('YZ', (y,z)):
            near(r['L'+label]+terms(10)[2]*(x-x.mean(1, keepdim=True)), eye[hard]-1/n)
            soft = r['M'+label]
            assert (soft[th.arange(len(x)),hard] == .5).all()
            near(soft.sort(1).values, ey.sort(1).values)
        near((r['MY']*r['MZ']).sum(1), th.zeros(len(x), dtype=x.dtype))
        # Exact conditional mean of M by summing the finite auxiliary assignment set.
        for i in range(3):
            options = [j for j in range(n) if j not in (y[i], z[i])]
            outcomes = [(j,k) for j in options for k in options if j != k]
            probs = (eye[[y[i],z[i]]]+eye[outcomes]).mean(0)/2-1/n
            near(probs.mean(0), .375*((eye[y[i]]+eye[z[i]])/2-1/n))
            near(probs[0]-probs[1], .5*(eye[y[i]]-eye[z[i]]))
    print('source identities, CDF and reflected CDF, K/M where applicable', n, len(x), 'passed')


def stock(d, n):
    if (d, n) in zoo.FILES:
        for seed in range(5):
            np.testing.assert_array_equal(pack(zoo.checkpoint(seed, 0, (d,n))),
                                          zoo.flat(zoo.initialize(seed, (d,n))))
    g = generator(1478)
    k = state(d, n, 0)
    grouped = Group(['HY','HZ'],d,n,0)
    ref = zoo.training(zoo.initialize(0, (d,n)))
    eye = th.eye(n)
    for t in range(128):
        x = th.randn(BATCH, n, generator=g)
        y, z, yr, zr, _ = base(x)
        a, b = labels(x.double().numpy())
        ar, br = labels(-x.double().numpy())
        for got, want in zip((y,z,yr,zr), (a,b,ar,br)):
            np.testing.assert_array_equal(got, want)
        arm = ('HY','HZ','EY','EZ')[t//32]
        target = dict(HY=y,HZ=z,EY=(eye[y]+eye[yr])/2,EZ=(eye[z]+eye[zr])/2)[arm]
        check = dict(HY=th.tensor(a),HZ=th.tensor(b),EY=(eye[a]+eye[ar])/2,
                     EZ=(eye[b]+eye[br])/2)[arm]
        update(k, rate(d,t), x, arm, target)
        grouped.step(rate(d,t),x,None,dict(HY=target,HZ=z))
        zoo.update(ref,x,check)
        np.testing.assert_array_equal(zoo.flat(k[0]), zoo.flat(ref[0]))
        np.testing.assert_array_equal(zoo.flat(grouped.nets['HY']), zoo.flat(ref[0]))
        for p, q in zip(k[0].parameters(), ref[0].parameters()):
            for name, v in k[1].state[p].items():
                assert th.equal(v, ref[1].state[q][name])
        for name in ('exp_avg','exp_avg_sq'):
            actual = grouped.opt.state[grouped.w][name].view(2,-1)[0]
            expected = th.cat([ref[1].state[q][name].flatten() for q in ref[0].parameters()])
            assert th.equal(actual,expected)
    print('stock archive initialization where available and mixed 128-step schedule, grouped and separate weights and moments exact',
          d,n,128*BATCH)


def signed(d,n):
    x = th.randn(313,n, generator=generator(999))
    goals = targets(x, th.eye(n), generator(32), generator(43), None)
    largest = 0
    for arm, q in goals.items():
        if arm[0] not in 'ABXOUL':
            continue
        net, opt = state(d,n,0)
        z = net[1](net[0](x[...,None])[1][0])
        lp = z.log_softmax(1)
        loss = -((q+1/n)*lp).sum(1).mean()
        if arm[0] in 'AX':
            loss = loss + lp.mean()
        loss.backward()
        ref = th.cat([p.grad.flatten() for p in net.parameters()])
        update((net,opt), .0001, x, arm, q)
        test = th.cat([p.grad.flatten() for p in net.parameters()])
        largest = max(largest, (ref-test).abs().max().item())
    assert largest < 1e-7
    print('signed-source gradient vs independent log losses', d,n, largest)


def dry_run():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    import audit
    from core import CACHE, keys
    from force import integrate, orbit
    from forecast_report import evaluate
    from az.field import unpack
    from evaluate import main
    from report import load, tests, tables

    with TemporaryDirectory(dir=CACHE) as tmp:
        root = Path(tmp)
        for d,n in CELLS:
            rows = np.stack([zoo.flat(zoo.initialize(j,(d,n))) for j in range(5)])
            w = np.stack([[rows[(i+j)%5] for i in range(len(keys(n)))] for j in range(3)])
            np.savez(root/f'weights{d}_{n}.npz', w=w, g=np.zeros((*w.shape[:2],3,4)))
            a,b = [orbit(n,j,720) for j in (1,2)]
            g = np.stack([[integrate(unpack(p,d,n),q) for q in (a,b)] for p in w[:,0]])
            np.savez(root/f'force{d}_{n}.npz',g=g,w0=w[:,0],count=720)
        dest = root/'dry.npz'
        main(root,dest)
        audit.FIRST = 0
        audit.retain(dest,root/'sub.npz')
        audit.recount(root,root/'sub.npz')
        evaluate(root)
        data = load(dest)
        tests(data)
        tables(data)


if __name__ == '__main__':
    setup()
    if 'dry' in sys.argv:
        dry_run()
        sys.exit(0)
    print('versions',sys.version.split()[0],th.__version__, np.__version__, scipy.__version__)
    for n in (3,10):
        source_check(n)
    for d,n in CELLS:
        signed(d,n)
        stock(d,n)
