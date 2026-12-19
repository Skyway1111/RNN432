"""Causal add-backs around the observed label-space crossover. All supervision has the same pair contrast."""
import hashlib
from pathlib import Path
import sys
from time import process_time

import numpy as np
import torch as th

from decide import ARMS, panels, predict
from learn import Group, logits, rate, setup, tensor_targets
from report import interval
from task import BATCH, ROOT, START, STOPS, TMP, WIDTHS


CELLS = [(d,n) for n in (4,5) for d in WIDTHS]
PAIRS = ['pure','additive','model','both','hard']


class Common(Group):
    def autograd(self,x,q,fresh):
        self.w.grad.zero_()
        n = x.shape[1]
        for j,net in enumerate(self.nets.values()):
            z = logits(net,x)
            v = -q['BC'[j%2]]
            if j//2 in (0,2):
                v = v-(q['A']-1/n)
            if j//2 in (1,2):
                v = v+(z.detach().softmax(1)-1/n)
            z.backward(v/len(x))
        return []


def train(seed,d,n,stop):
    g = Common(d,n,seed,'abcdef')
    rng = th.Generator().manual_seed(seed+1000000)
    snaps = []
    for t in range(stop):
        x = th.randn(BATCH,n,generator=rng)
        g.update(x,tensor_targets(x,None),None,rate(d,t))
        if t+1 in STOPS or t+1==stop:
            snaps.append(g.w.detach().numpy().copy())
    weights = np.stack(snaps)
    assert np.isfinite(weights).all()
    return weights


def check():
    d,n = 8,5
    g = Common(d,n,1689026,'abcdef')
    x = th.randn(BATCH,n,generator=th.Generator().manual_seed(1689027))
    q = tensor_targets(x,None)
    g.autograd(x,q,None)
    # CE with signed unit mass, or just the linear reward, should give the same derivative.
    expected = []
    for i,net in enumerate(g.nets.values()):
        z = logits(net,x)
        v = q['BC'[i%2]]+(q['A'] if i//2!=1 else 1/n)
        if i//2==0:
            loss = -((v-1/n)*z).sum()/BATCH
        else:
            loss = th.nn.functional.cross_entropy(z,v)
        grads = th.autograd.grad(loss,tuple(net.parameters()))
        expected.append(th.nn.utils.parameters_to_vector(grads))
    err = (g.w.grad-th.stack(expected)).abs().max().item()
    all_contrasts = g.w.grad[::2]-g.w.grad[1::2]
    error = (all_contrasts-all_contrasts[0]).abs().max().item()
    assert max(err,error)<3e-7
    print('Add-back derivative maximum errors, independent losses and pair contrasts',err,error)


def run(mode,count,stop):
    assert mode in ('pilot','train','replay')
    setup()
    if mode=='pilot':
        check()
    base = 1689028 if mode=='pilot' else START
    digest = hashlib.sha256()
    for seed in range(base,base+count):
        tic = process_time()
        for d,n in CELLS:
            w = train(seed,d,n,stop)
            dst = TMP/f'common-{seed}-{d}-{n}.npy'
            if mode=='train':
                np.save(dst,w)
            if mode=='replay':
                np.testing.assert_array_equal(w,np.load(dst))
            digest.update(w.tobytes())
        print('common',mode,seed,stop,'cpu_s',round(process_time()-tic,4),flush=True)
    print('common',mode,base,count,'sha256',digest.hexdigest())


def stats(seed,d,n,step,wt):
    extra = np.load(TMP/f'common-{seed}-{d}-{n}.npy')[wt].astype(float)
    with np.load(TMP/f'train-{seed}-{d}-{n}.npz') as tr:
        initial = tr['initial'].astype(float)
        weights = dict(zip(ARMS,tr['snap'][wt+1,0].astype(float)))
    with np.load(TMP/f'force-{seed}-{d}-{n}.npz') as z:
        f = dict(zip(z['keys'],z['g'].mean(0)))
    fixed = np.load(TMP/f'decide-{seed}-{d}-{n}.npy')
    old = fixed[:,0].reshape(-1)%16
    start = 1+len(ARMS)*wt
    base = dict(zip(ARMS,fixed[:,start:start+len(ARMS)].transpose(1,0,2).reshape(len(ARMS),-1)))
    xp = np.vstack([x for x,y in panels(n)])
    labels = np.concatenate([y['N'] for x,y in panels(n)])
    codes = [predict(w,d,xp) for w in extra]
    out = []
    sl = slice(d,d+d*d)
    for j,k in enumerate(PAIRS):
        if k in ('pure','hard'):
            a,b = 'BC' if k=='pure' else 'NZ'
            wa,wb = weights[a],weights[b]
            ga,gb = f[a],f[b]
            ca,cb = base[a],base[b]
        else:
            i = 2*(j-1)
            wa,wb = extra[i:i+2]
            ca,cb = codes[i:i+2]
            shared = [f['A']+f['P'],-f['P'],f['A']][j-1]
            ga,gb = f['B']+shared,f['C']+shared
        xa,xb = (wa-initial)[sl],(wb-initial)[sl]
        ga,gb = ga[sl],gb[sl]
        va,vb = ca%16,cb%16
        same = va==vb
        new = same&(old!=va)
        out.append([ga@gb,ga@ga,gb@gb,xa@xb,xa@xa,xb@xb,
                    np.mean(same),np.mean(new),np.mean(new&(ca<16)&(cb<16)),
                    np.mean(va==labels),np.mean(vb==labels),
                    .5*(np.mean(va==base['N']%16)+np.mean(vb==base['Z']%16))])
    return np.array(out)


def summarize(path):
    with np.load(path) as z:
        data,stops = z['stats'],z['stops']
    count = data.shape[2]
    rng = np.random.default_rng(1685000)
    w = np.vstack([np.ones(count),np.eye(count)[rng.integers(count,size=(20000,count))].sum(1)])/count
    for t,arr in zip(stops,data):
        results = []
        print('\nCommon-signal intervention',t,'updates, equal cells at lengths four and five')
        print('d n source W0_Gcos actual_Rcos same_answer shared_new shared_new_strict Nacc_Narm Nacc_Zarm agrees_hard')
        for (d,n),row in zip(CELLS,arr):
            z = (w@row.reshape(count,-1)).reshape(len(w),len(PAIRS),-1)
            cos = [z[:,:,a]/np.sqrt(z[:,:,a+1]*z[:,:,a+2]) for a in (0,3)]
            v = np.concatenate((np.stack(cos,axis=-1),z[:,:,6:]),axis=-1)
            results.append(v)
            for label,x in zip(PAIRS,v[0]):
                print(d,n,label,*[f'{k:.6f}' for k in x])
        pooled = np.mean(results,axis=0)
        if t==128:
            for j in (1,2):
                print('Rcos',PAIRS[j],'minus pure > .20',interval(pooled[:,j,1]-pooled[:,0,1]))
        if t==512:
            print('shared new additive minus model > .05',interval(pooled[:,1,3]-pooled[:,2,3]))
            print('strict sensitivity',interval(pooled[:,1,4]-pooled[:,2,4]))
        print('both minus pure, actual R cosine',interval(pooled[:,3,1]-pooled[:,0,1]))
        print('both minus pure, shared new',interval(pooled[:,3,3]-pooled[:,0,3]))


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='summary':
        summarize(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'common.npz')
    elif mode=='score':
        count,stop = map(int,sys.argv[2:])
        stops = [k for k in STOPS if k<=stop]
        table = np.array([[[stats(s,d,n,t,i) for s in range(START,START+count)]
                           for d,n in CELLS] for i,t in enumerate(stops)])
        assert np.isfinite(table).all()
        np.savez_compressed(TMP/'common.npz',stats=table,stops=stops)
        summarize(TMP/'common.npz')
    else:
        run(mode,*map(int,sys.argv[2:]))
