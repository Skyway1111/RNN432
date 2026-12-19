"""Cheap independent integration, gradient, optimizer and projection checks."""
from fractions import Fraction as Q
from functools import cache
import sys

import numpy as np
from scipy.special import ndtr
import torch as th

from az import field, teachers, zoo
from exact import posterior
from forces import backward, initial, orbit, order_pairs, panels
from learn import Group, logits, rate, setup, tensor_targets
from task import BATCH, EXTRA, HARD, LENGTHS, MAIN, PAIR, kernel, targets, zero_force


@cache
def quadrature(m):
    """Exact open interpolatory rule on [0,1]."""
    nodes = [Q(j+1,m+1) for j in range(m)]
    rule = []
    for a in nodes:
        p = [Q(1)]
        for b in nodes:
            if a != b:
                p = [(x-b*y)/(a-b) for x,y in zip([0]+p,p+[0])]
        rule.append((a,sum(x/(j+1) for j,x in enumerate(p))))
    for r in range(m):
        assert sum(x**r*w for x,w in rule) == Q(1,r+1)
    return rule


def integrate(known,m):
    """Integrate one missing coordinate. With none left, use the hard rule itself."""
    cuts = sorted([0,*known,1])
    def rank(t):
        return sorted([t,*known],reverse=True)
    def tests(y):
        a,b,c,d = (rank(y)+[0])[:4]
        return 2*a-1-b, a+b-1-c, a+c-1-d
    more = set(cuts)
    for start,end in zip(cuts,cuts[1:]):
        for a,b in zip(tests(start),tests(end)):
            if a*b < 0:
                more.add(start+(end-start)*a/(a-b))
    out = [[0]*len(known) for _ in range(2)]
    for start,end in zip(sorted(more),sorted(more)[1:]):
        for t,w in quadrature(m):
            u = rank(start+t*(end-start))
            if m>1:
                pred = posterior(u,m-1,Q(1))
            else:
                z = 0 if 1-u[0]>u[2]-(u[3] if len(u)>3 else 0) else 2
                pred = [[int(i==winner) for i in range(len(u))] for winner in (1,z)]
            for v,g in zip(out,pred):
                for j,p in enumerate(known):
                    v[j] += w*(end-start)*g[u.index(p)]
    return tuple(out)


def check_integration():
    rng = np.random.default_rng(1689010)
    count = 0
    for n in LENGTHS:
        for k in range(2,n):
            for _ in range(12):
                u = sorted([Q(int(x),20003) for x in rng.choice(20002,k,replace=False)+1],reverse=True)
                assert integrate(u,n-k)==posterior(u,n-k,Q(1)), (u,n)
                count += 1
    print('Exact recursive posterior integrals to hard ranks',count)


def test_targets():
    rng = np.random.default_rng(1689011)
    errs = []
    for n in LENGTHS:
        x = rng.normal(size=(4096,n))
        y,(a,b,d,f,l,last) = targets(x,diagnostic=True)
        for k in 'NZ':
            np.testing.assert_array_equal(y[k],teachers.labels(x)[k])
        other = teachers.pairs(x)
        np.testing.assert_allclose(other,d,atol=2e-13)
        np.testing.assert_allclose(a,field.signals(x)['additive'],atol=2e-13)
        # Derive switching positions from the three midpoint distances independently.
        u = ndtr(x)
        order = np.argsort(-u,axis=1)
        top = order[:,:3]
        mid = (1+u[np.arange(len(x)),order[:,3]])/2 if n>3 else np.full(len(x),.5)
        offset = np.take_along_axis(u,top,1)-mid[:,None]
        i,j,k = np.take_along_axis(top,np.argsort(-abs(offset),axis=1),1).T
        r = np.arange(len(x))
        choices = np.where((u[r,i]-mid)*(u[r,j]-mid)>0,j,k)
        np.testing.assert_array_equal(choices,y['N'])
        np.testing.assert_array_equal(j+k-choices,y['Z'])
        for key,flag in zip('FLIJ',[(i<2)&(j<2),(i>=n-2)&(j>=n-2),(i==0)|(j==0),(i==n-1)|(j==n-1)]):
            np.testing.assert_array_equal(flag,y[key]==y['Z'])
        rev = targets(x[:,::-1],diagnostic=True)
        for k,g in zip(HARD,'NZLFJI'):
            np.testing.assert_array_equal(n-1-rev[0][k],y[g])
        np.testing.assert_allclose(f,rev[1][4][:,::-1],atol=2e-13)
        # Pair sums from rank counts, with each one-coordinate projection removed.
        for t in range(24):
            check = np.zeros((2,n))
            for i0 in range(n):
                for j0 in range(i0):
                    ind = sorted([i0,j0],key=lambda j:-u[t,j])
                    p,q = posterior(u[t,ind],n-2,1.)
                    for h,v in enumerate((p,q)):
                        cur = np.full(n,(1-sum(v))/(n-2))
                        cur[ind] = v
                        check[h] += cur-1/n
            check -= (n-1)*a[t]
            errs.append(np.max(abs(check-[b[t],b[t]-d[t]])))
        assert np.max(abs(last.sum(1)))<2e-13
        q = kernel(n)
        p = kernel(n,64)
        np.testing.assert_allclose(q,p,atol=5e-12,rtol=1e-10)
        np.testing.assert_allclose(q[0,2,-1],(1-field.terms(n)[1])/(n*(n-1)),atol=5e-12)
        print('kernel n',n,'B,C rows first penultimate last, P/Q/H',
              np.round(q[:,:,[0,-2,-1]],9).tolist())
    print('Hard N,Z,A,B reversal & midpoint masks, N2,Z2 vs posterior sums, max discrepancy',max(errs))
    assert max(errs)<2e-13


def torch_force(w,x,y):
    i,r,o = [th.tensor(p,requires_grad=True) for p in w]
    h = th.zeros((len(x),len(i)),dtype=th.float64)
    for t in th.tensor(x).T:
        h = th.relu(t[:,None]*i + h@r.T)
    value = ((h@o.T)*th.tensor(y)).sum()/len(x)
    return th.nn.utils.parameters_to_vector(th.autograd.grad(value,(i,r,o))).numpy()


def check_force():
    errs = []
    for n in (3,5,10):
        d = 8
        w = field.unpack(zoo.flat(zoo.initialize(1689012,(d,n))),d,n)
        x,q = panels(n,1689013,9)
        pred = initial(w,(x,q))
        h,p = field.states(w,x)
        for k in 'NZBC':
            y = q[k]-p if k in 'NZ' else q[k]
            errs.append(np.max(abs(pred[k]-torch_force(w,x,y))))
            # Direct per-example moments into expected second minibatch moment.
            gs = backward(w,x,h,y,len(x))
            v = gs.mean(0)**2+gs.var(0)/BATCH
            errs.append(np.max(abs(v-pred['v'+k])))
        for k in 'bcH':
            errs.append(np.max(abs(pred[k]-torch_force(w,x,q[k]))))
        for idx,(x,g) in enumerate(orbit(n,1689014,5)):
            if not idx:
                y = teachers.labels(x)
                np.testing.assert_array_equal(g,np.eye(n)[y['N']]-np.eye(n)[y['Z']])
                v = ndtr(x)
                cut = np.sort(v,axis=1)[:,-4] if n>3 else np.zeros(len(v))
                pair = np.argsort(-np.where(v>cut[:,None],abs(v-(cut[:,None]+1)/2),-1),axis=1)[:,:2]
                np.testing.assert_array_equal(pair,np.repeat(order_pairs(n),128,axis=0))
            h,_ = field.states(w,x)
            est = backward(w,x,h,g,n*(n-1))
            errs.append(np.max(abs(est.mean(0)-torch_force(w,x,g))))
        # At R=0 force from the last pair alone, integrated over eight signed triangles.
        xg,wg = np.polynomial.legendre.leggauss(44)
        a = (xg[:,None]+1)*4.5 + np.zeros((44,44))
        b = (xg[None,:]+1)*a/2
        mass = (wg[:,None]*wg[None,:]*2.25*a*np.exp(-.5*(a*a+b*b))/(2*np.pi)).ravel()
        ab = np.concatenate([np.stack((i.ravel(),j.ravel()),1)
                             for i,j in ((a,b),(a,-b),(-a,b),(-a,-b),(b,a),(b,-a),(-b,a),(-b,-a))])
        v = np.zeros((len(ab),n))
        v[:,-2:] = ab
        *_,l,p = targets(v,diagnostic=True)[1]
        w0 = w._replace(Wh=np.zeros_like(w.Wh))
        for k,source in enumerate([p,p-l]):
            f = torch_force(w0,v,source*np.tile(mass,8)[:,None]*len(v))
            g = field.unpack(f,d,n)
            errs.append(np.max(abs(g.Wh-zero_force(w,kernel(n)[k]))))
            errs.append(max(abs(g.Wi).max(),abs(g.Wo).max()))
    print('Forces, moments, sign-orbit masks, zero R gate formula vs PyTorch max discrepancy',max(errs))
    assert max(errs)<5e-12


def check_train(d,n,steps):
    seed = 1689015
    arms = MAIN+EXTRA
    g = Group(d,n,seed,arms)
    states = {k:zoo.training(zoo.initialize(seed,(d,n))) for k in arms}
    rng,rep = (th.Generator().manual_seed(seed+i*1000000) for i in (1,2))
    errors = np.zeros(len(arms))
    for t in range(steps):
        x = th.randn(BATCH,n,generator=rng)
        fresh = th.randn(BATCH,n,generator=rep)
        y = tensor_targets(x,None)
        y['R'] = teachers.batch(fresh)['N']
        g.update(x,y,fresh,rate(d,t))
        scaled = []
        for k,(net,opt,schedule) in states.items():
            if k in 'uv':
                opt.zero_grad(set_to_none=True)
                z = logits(net,x)
                adj = th.nn.functional.one_hot(y['N'],n)-y['f' if k=='u' else 'l']
                (z*adj).sum().div_(len(x)).backward()
                delta = [p.grad.clone() for p in net.parameters()]
                scaled.append((net,opt,schedule,delta,th.nn.utils.parameters_to_vector(delta).norm()))
            elif k in PAIR:
                opt.zero_grad(set_to_none=True)
                (-logits(net,x)*y[k]).sum().div_(len(x)).backward()
                opt.step()
                schedule.step()
            else:
                zoo.update((net,opt,schedule),fresh if k=='R' else x,y[k])
        for net,opt,schedule,delta,norm in scaled:
            opt.zero_grad(set_to_none=True)
            th.nn.functional.cross_entropy(logits(net,x),y['N']).backward()
            factor = min(s[-1] for s in scaled)/norm.clamp_min(1e-30)
            for p,u in zip(net.parameters(),delta):
                p.grad.add_(factor*u)
            opt.step()
            schedule.step()
        for j,k in enumerate(arms):
            err = np.max(abs(zoo.flat(g.nets[k])-zoo.flat(states[k][0])))
            errors[j] = max(errors[j],err)
    print('Independent AdamW',d,n,steps,'updates',arms,'maximum error',errors.max())
    assert errors.max()==0


if __name__=='__main__':
    setup()
    check_integration()
    test_targets()
    check_force()
    for d,n in ((8,3),(16,5),(8,10)):
        check_train(d,n,12)
