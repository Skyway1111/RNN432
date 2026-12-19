"""Independent Torch replication and an analytic forecast from additive preactivation."""
from itertools import product
import sys

import numpy as np
import torch

from az import zoo
from audit import torch_net
from cubes import sample, signal
from triples import COUNT, POWER, Results, center, digest, stamp, weights

BITS = np.array(list(product((-1,1),repeat=3)))
CHI = BITS.prod(1)
LOW = np.column_stack((np.ones(8),BITS)).T/8


def tent(x):
    a,b,c,d = x
    lo,hi = abs(abs(a)-abs(d)),abs(a)+abs(d)
    start,end = abs(abs(b)-abs(c)),abs(b)+abs(c)
    length = np.maximum(0,np.minimum(end,hi)-np.maximum(start,lo))
    return -np.sign(a*b*c*d)*length


def check():
    u = np.random.default_rng(1937896).normal(size=(4,10000))
    u[:,:625] = np.array(list(product(range(-2,3),repeat=4))).T
    expected = CHI@np.maximum(8*LOW.T@u,0)
    print('tent error',np.max(abs(expected-tent(u))))
    np.testing.assert_allclose(expected,tent(u),atol=1e-13)


def grid(data,t):
    x,pair,other = data
    slots = np.column_stack((pair,np.full(len(x),t)))
    rows = np.arange(len(x))[:,None]
    result = np.tile(x,(8,1,1))
    result[:,rows,slots]=np.where(BITS[:,None,:]>0,x[rows,slots],other)
    return result


def delta(x):
    return np.einsum('i,ijk->jk',CHI,x)


@torch.no_grad()
def states(net,x):
    out = net[0](torch.from_numpy(x.reshape(-1,10,1)))[0]
    return out[:,-2:,:].contiguous().view(*x.shape[:2],2,16).numpy()


def receivers(w,net,cal):
    h = states(net,cal)[:,:,1,:]
    power = np.mean(delta(h)**2,0)*np.sum(center(w[2].T)**2,axis=1)
    return np.argsort(-power)[:4]


def test(w,net,x,t,selected,shams):
    a,r,o = w
    seen = states(net,x[:7])
    s = seen[:,:,0]@r.T + x[:7,:,9,None]*a
    unknown = -np.einsum('i,ijk->jk',CHI[:7],s)
    y = seen[:,:,1]
    pred = -np.einsum('i,ijk->jk',CHI[:7],y)
    base = pred@o.T
    complete = np.concatenate((s,unknown[None]))
    slopes = np.einsum('ij,jkl->ikl',LOW,complete)
    formula = tent(slopes)@o.T
    def four(p):
        return (np.maximum(unknown[:,p],0)-pred[:,p])@o[:,p].T
    nominal = four(selected) if t==9 else (np.maximum(unknown,0)-pred)@o.T
    q = {'pair':base,'nominal':base+nominal,'formula':base+formula,'flip':base-formula}
    if t==9:
        for j,k in enumerate(shams):
            q['sham'+str(j)] = base+four(k)
    # Reveal the eighth forward pass only after all forecasts.
    held = states(net,x[7:])[0]
    z = held[:,1]@o.T
    actual_s = held[:,0]@r.T+x[7,:,9,None]*a
    if t==9:
        np.testing.assert_allclose(actual_s,unknown,atol=1e-11)
    complete[7]=actual_s
    np.testing.assert_allclose(delta(np.maximum(complete,0))@o.T,z-base,atol=1e-11)
    winner = z.argmax(1)
    task = np.argpartition(x[7],-2,axis=1)[:,-2]
    wrong = winner!=task
    def metric(v):
        c = v.argmax(1)
        p = base.argmax(1)
        good = (c==winner).astype(float)
        both = (c!=task)&(p!=task)&wrong
        return np.r_[good.mean(),good[wrong].mean(),np.mean((good-(p==winner))*both)]
    out = {}
    for k in ('pair','nominal','formula','flip','sham'):
        if k=='sham':
            if t!=9:
                continue
            value=np.mean([metric(v) for name,v in q.items() if name.startswith(k)],axis=0)
        else:
            value=metric(q[k])
        for suffix,m in zip(('A','R','wrong2'),value):
            out[k+suffix]=m
    edit = held[:,1]-delta(abs(complete))/16
    actual = (edit@o.T).argmax(1)
    changed = actual!=winner
    out['changed']=changed.mean()
    for k,correction in (('nominal',nominal),('formula',formula),('flip',-formula)):
        chosen = (z-correction/8).argmax(1)
        success = changed&(chosen==actual)
        out[k+'F1'] = 2*success.sum()/max(1,changed.sum()+(chosen!=winner).sum())
        out[k+'wrongRecall'] = (success&wrong).sum()/max(1,(changed&wrong).sum())
    return out,(z-base,nominal,formula)


def run(dev):
    check()
    seed = 1937897 if dev else 1931002
    rng = np.random.default_rng(seed)
    n = 1024 if dev else 8192
    data = (rng.normal(size=(n,10)),np.sort(rng.random((n,8)).argsort(1)[:,:2],1),
            rng.normal(size=(n,3)))
    cal=grid(sample(1937530 if dev else 1925001,8192),9)
    print('overlap',seed,n,digest(*data),digest(cal))
    for t in (8,9):
        x = grid(data,t)
        u = signal(*data,t)
        rows=[]
        for i in range(1 if dev else COUNT):
            w = zoo.checkpoint(i,2**22) if dev else weights(i,'N4096')
            net = torch_net(w)
            sites = receivers(w,net,cal) if t==9 else []
            shams = [rng.permutation(16)[:4] for _ in range(16)]
            q,channels = test(w,net,x,t,sites,shams)
            for k,v in zip(('native','nominal','formula'),channels):
                q[k+'Signal']=np.sum(v*u)/len(u)/(8*float(POWER))
            if t==9:
                print('overlap receivers',i,*sites)
            if i==0:
                print('overlap columns',*q)
            stamp(f'overlap {t+1} {i} {digest(*w)}',q.values())
            rows.append(q)
        b=Results(len(rows))
        def get(k):
            return np.array([v[k] for v in rows])
        name=f'tent.{t+1}.'
        for k in rows[0]:
            b.report(name+k,get(k))
        for k in ('nominal','formula','flip'):
            for suffix in ('A','R'):
                cut = .005 if k=='formula' else None
                b.report(name+k+'-pair'+suffix,get(k+suffix)-get('pair'+suffix),cut)
        b.ratio(name+'fraction',get('formulaA')-get('pairA'),get('nominalA')-get('pairA'),.50)
        if t==9:
            b.report(name+'nominal-shamA',get('nominalA')-get('shamA'))


if __name__=='__main__':
    run('dev' in sys.argv)
