"""Independent n5 check of the initial Adam direction on the sign of each start's dot."""
import hashlib
import sys
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import ndtr
import torch as th

from az import field, zoo
from forces import panels
from learn import Group, rate, setup
from report import interval
from task import BATCH, MAIN, ROOT, START, STOPS, TMP, kernel, projections, zero_force

BASE = 1671000
WIDTHS = (8,16,4)
N = 5


def cos(x,y):
    a,b = x.ravel(),y.ravel()
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return (a@b)/norm if norm else 0.


def designs():
    return [panels(N,k+N,16) for k in (1680000,1680100)]


def pair_moments(w,x,y):
    """Recurrent Jacobian per row, separate implementation and reduction order."""
    i,r,o = w
    d = len(i)
    sums = np.zeros((2,2,d,d))
    for j in range(0,len(x),2048):
        k = slice(j,j+2048)
        h = np.zeros((len(x[k]),N,d))
        for t in range(N):
            h[:,t] = np.maximum(0,h[:,t-1]@r.T+x[k,t,None]*i)
        a = np.empty_like(h[:,1:])
        for u,arm in enumerate('BC'):
            back = y[arm][k]@o
            for t in reversed(range(1,N)):
                a[:,t-1] = back*(h[:,t]>0)
                back = a[:,t-1]@r
            gradients = a.transpose(0,2,1)@h[:,:-1]
            sums[u,0] += np.sum(gradients,0)
            sums[u,1] += np.einsum('bij,bij->ij',gradients,gradients)
    g,v = (sums/len(x)).transpose(1,0,2,3)
    return g,g*g+(v-g*g)/BATCH


def predict(seed,d,grids,controls=False):
    w = field.unpack(zoo.flat(zoo.initialize(seed,(d,N))),d,N)
    g,v = np.mean([pair_moments(w,*panel) for panel in grids],axis=0)
    adam = g/(np.sqrt(v)+1e-8)
    simple = [zero_force(w,k) for k in kernel(N)]
    result = [cos(*g),cos(*adam),cos(*simple)]
    if controls:
        scalar = (v-g*g).mean((1,2),keepdims=True)
        for alt in (np.sign(g),np.sign(g)*np.sqrt(np.abs(g)),g/(np.sqrt(v.mean(0))+1e-8),
                    g/(np.sqrt(g*g+scalar)+1e-8)):
            result.append(cos(*alt))
    return np.array(result)


def learn(seed,d):
    group = Group(d,N,seed,'BC')
    r = slice(d,d+d*d)
    init = group.w[:,r].detach().numpy().astype(float)
    rng = th.Generator().manual_seed(seed+1000000)
    obs = []
    for t in range(STOPS[-1]):
        x = th.randn(BATCH,N,generator=rng)
        u = 1-ndtr(-x.numpy().astype(float))
        _,b,delta,*_ = projections(u)
        q = {'B':th.from_numpy(b).float(),'C':th.from_numpy(b-delta).float()}
        group.update(x,q,None,rate(d,t))
        if t+1 in STOPS:
            move = group.w[:,r].detach().numpy()-init
            obs.append(cos(*move))
    return np.array(obs)


def pilot():
    g = designs()
    tic = process_time()
    test = np.array([predict(1689030,d,g) for d in WIDTHS])
    print('forecast per start cpu_s',process_time()-tic)
    for d in WIDTHS[:2]:
        y = predict(START,d,g)
        with np.load(TMP/f'force-{START}-{d}-{N}.npz') as z:
            v = dict(zip(z['keys'],z['g'].mean(0)))
            r = slice(d,d+d*d)
            a = [v[k][r]/(np.sqrt(v['v'+k][r])+1e-8) for k in 'BC']
            np.testing.assert_allclose(y,[cos(v['B'][r],v['C'][r]),cos(*a),cos(*z['zero'])],atol=5e-13,rtol=0.)
    assert np.isfinite(test).all()
    tic = process_time()
    for d in WIDTHS:
        obs = learn(START if d!=4 else 1689030,d)
        if d!=4:
            with np.load(TMP/f'train-{START}-{d}-{N}.npz') as z:
                r = slice(d,d+d*d)
                ref = z['snap'][1:,0][:,[MAIN.index(k) for k in 'BC'],r].astype(float)-z['initial'][r]
                np.testing.assert_array_equal(obs,np.array([cos(*m) for m in ref]))
    print('training per start cpu_s',process_time()-tic,'both d8,d16 cosine checks exact')


def summarize(data,rivals=None):
    x = data[:,:,:3]
    n = x.shape[1]
    rng = np.random.default_rng(1685001)
    boot = np.zeros((20001,n))
    boot[0] = 1
    np.add.at(boot,(np.arange(1,len(boot))[:,None],rng.integers(n,size=(20000,n))),1)
    boot /= n
    predictions = {'Adam':x[:,:,1],'raw':x[:,:,0],'R0':x[:,:,2],
                   'positive':np.ones(x.shape[:2]),'negative':-np.ones(x.shape[:2]),
                   'other':np.roll(x[:,:,1],1,axis=1)}
    for j,step in enumerate(STOPS):
        true = data[:,:,3+j]
        print('Independent individual-dot verification',step,'n=5',BASE,'through',BASE+n-1)
        for d,z in zip(WIDTHS,true):
            print('d',d,'positive',int(sum(z>0)),'negative',int(sum(z<0)),'zero',int(sum(z==0)))
        hits = {k:.5+.5*np.sign(y)*np.sign(true) for k,y in predictions.items()}
        for name,sl in [('d8,16',slice(2)),('d4',slice(2,3))]:
            for k,hit in hits.items():
                p = hit[sl].mean(0)
                err = np.abs(predictions[k][sl]-true[sl]).mean(0)
                print(name,k,'hits',hit[sl].sum(),'/',hit[sl].size,interval(boot@p),'cosine MAE',interval(boot@err))
            gain = (hits['Adam'][sl]-hits['raw'][sl]).mean(0)
            print(name,'Adam minus raw',interval(boot@gain))
        if rivals is not None:
            print('Post hoc controls at',step,'d8 and d16')
            for key,u in zip(('sign','signed-root','common-v','scalar-variance'),rivals.transpose(2,0,1)):
                z = .5+.5*np.sign(u[:2])*np.sign(true[:2])
                diff = (hits['Adam'][:2]-z).mean(0)
                print(key,'sign',interval(boot@z.mean(0)),'cosine MAE',
                      interval(boot@abs(u[:2]-true[:2]).mean(0)),'Adam minus control',interval(boot@diff))


def main():
    mode = sys.argv[1]
    path = TMP/'individual.npz'
    if mode=='summary':
        with np.load(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'individual.npz') as z:
            summarize(z['data'],z['rivals'])
        return
    setup()
    if mode=='rivals':
        with np.load(path) as z:
            data = z['data']
        g = designs()
        out = np.array([[predict(s,d,g,True) for s in range(BASE,BASE+data.shape[1])] for d in WIDTHS])
        np.testing.assert_array_equal(out[:,:,:3],data[:,:,:3])
        np.savez_compressed(path,data=data,rivals=out[:,:,3:])
        print('Recomputed every original forecast exactly, added post hoc controls.')
        summarize(data,out[:,:,3:])
        return
    if mode=='pilot':
        pilot()
        return
    start,count = map(int,sys.argv[2:])
    assert mode in ('forecast','train','replay')
    grids = designs() if mode=='forecast' else None
    digest = hashlib.sha256()
    tic = process_time()
    values = []
    for seed in range(start,start+count):
        out = np.array([predict(seed,d,grids) if grids else learn(seed,d) for d in WIDTHS])
        assert np.isfinite(out).all()
        values.append(out)
        digest.update(out.tobytes())
        if len(values)%16==0:
            print(mode,len(values),round(process_time()-tic,3),'CPU s',flush=True)
    print(mode,start,count,'sha256',digest.hexdigest(),flush=True)
    result = np.stack(values,axis=1)
    if mode=='forecast':
        np.save(TMP/'repeat_forecast.npy',result)
    elif mode=='train':
        assert start==BASE
        x = np.load(TMP/'repeat_forecast.npy')
        data = np.concatenate([x,result],2)
        np.savez_compressed(path,data=data)
        summarize(data)
    else:
        z = np.load(path)['data'][:,start-BASE:start-BASE+count,3:]
        np.testing.assert_array_equal(z,result)


if __name__=='__main__':
    main()
