"""Compare two objectives after fitting the confidence or the whole output layer."""
import sys
import time
import resource

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, softmax

from archive import load
from az.field import unpack
from readout import hidden
from release import fit_decoders
from report import Pairs
from spec import A, CACHE, FIRST, HERE, TEST, TIMES

STAGES = [(32768,a) for a in 'NKPT'] + [(65536,a) for a in 'NKP']
FIELDS = 'scale CE H mid L acc'.split()
METHODS = ('native','tuned','refit')


def samples(seed,n):
    x = np.random.default_rng(seed).normal(size=(n,10))
    return x,x.argsort(1)[:,-2]


def centered(z,y,a):
    gold = z[np.arange(len(y)),y,None]
    return z-(a*gold+(1-a)*z.mean(1,keepdims=True))


def scale(z):
    def derivative(t):
        return np.sum(z*softmax(z*t,axis=1))
    if derivative(1e-6)>=0:
        return 1e-6
    if derivative(1024)<=0:
        return 1024.
    return brentq(derivative,1e-6,1024)


def score(z,y,a,rank,t=1.):
    loss = logsumexp(t*centered(z,y,a),axis=1)
    by_rank = np.bincount(rank,weights=loss)/len(loss)
    np.testing.assert_allclose(by_rank.sum(),loss.mean(),atol=1e-12)
    return [t,loss.mean(),*by_rank,(z.argmax(1)==y).mean()]


def build(pilot):
    w,_,s = load(CACHE if pilot and not (HERE/'weights.npz').exists() else HERE)
    fit,truth = samples(TEST+50,16384)
    calib,label = samples(TEST+70,4096)
    x,y = samples(TEST+71,32768)
    rank = (x>x[:,-1:]).sum(1).clip(max=2)
    indices = [0] if pilot else np.arange(32,80)
    data,logs = [],[]
    start = time.monotonic()
    for i in indices:
        values,record = [],[]
        for t,arm in STAGES:
            model = unpack(w[arm][i,TIMES.searchsorted(t)].astype(float),16,10)
            heads,info = fit_decoders(hidden(model,fit),np.eye(10)[truth])
            c = hidden(model,calib)@model.Wo.T
            h = hidden(model,x)
            z = h@model.Wo.T
            metrics = []
            for a,wo in zip((1.,A),heads):
                mult = scale(centered(c,label,a))
                if pilot:
                    target = a*np.eye(10)[label]+(1-a)*.1
                    ce = lambda v: (logsumexp(v*c,axis=1)-(target*c*v).sum(1)).mean()
                    assert ce(mult)<=min(ce(mult*.999),ce(mult*1.001),ce(1))+1e-13
                    np.testing.assert_allclose(ce(mult),logsumexp(mult*centered(c,label,a),axis=1).mean())
                metrics.append([score(z,y,a,rank),score(z,y,a,rank,mult),score(h@wo.T,y,a,rank)])
            values.append(metrics)
            record.append(info)
        data.append(values)
        logs.append(record)
        if len(data)%8==0:
            print('risk through',s['seeds'][i],time.process_time())
    assert np.isfinite(data).all() and np.isfinite(logs).all()
    if not pilot:
        np.savez_compressed(HERE/'risk.npz',seeds=s['seeds'][indices],scores=data,fit=logs,
                            times=[t for t,_ in STAGES],arms=[a for _,a in STAGES],
                            labels=[1.,A],methods=METHODS,fields=FIELDS,counts=np.bincount(rank))
    print('pilot' if pilot else 'test',np.shape(data),'max gap bound',np.array(logs)[...,-1].max())
    print(f'Risk wall={time.monotonic()-start:.3f}s CPU={time.process_time():.3f}s RSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f}MiB')


def report():
    data = np.load(HERE/'risk.npz')
    x = data['scores']
    show = Pairs(len(x)).show
    print('Matched test cross-entropy on 48 held-out models, rank counts',data['counts'])
    print('H, mid and L are CE contributions. Refit scale=1 denotes use of fitted output as-is.')
    print('Optimizer false flags',(data['fit'][...,1]==0).sum(),'max gap bound',data['fit'][...,-1].max())
    print('time arm loss method',*FIELDS)
    for j,(t,arm) in enumerate(STAGES):
        for k,loss in enumerate(['hard','soft']):
            for m,method in enumerate(METHODS):
                print(t,arm,loss,method,*(f'{v:.7f}' for v in x[:,j,k,m].mean(0)))
    for t in [32768,65536]:
        for arm in 'NP':
            delta = x[:,STAGES.index((t,'K'))]-x[:,STAGES.index((t,arm))]
            for k,loss in enumerate(['hard','soft']):
                for m,method in enumerate(METHODS[1:],1):
                    name = f'K-{arm} {t} {loss} {method}'
                    show(name+' CE',delta[:,k,m,1], '<' if k else '>')
                    if k:
                        for i,f in enumerate(FIELDS[2:5],2):
                            show(name+' '+f,delta[:,k,m,i])


def costs(z,y,rank):
    r = A+.1*(1-A)
    correct = z[np.arange(len(y)),y]
    wrong = z[np.arange(10)!=y[:,None]].reshape(len(y),9)
    group = logsumexp(wrong,axis=1)
    # Factor the categorical prediction into truth mass and a conditional wrong distribution.
    binary = (np.logaddexp(correct,group)-r*correct-(1-r)*group
              +r*np.log(r)+(1-r)*np.log1p(-r))
    spread = (1-r)*(group-np.log(9)-wrong.mean(1))
    entropy = -r*np.log(r)-(1-r)*np.log((1-r)/9)
    excess = logsumexp(centered(z,y,A),axis=1)-entropy
    np.testing.assert_allclose(excess,binary+spread,atol=1e-12,rtol=0)
    assert min(binary.min(),spread.min())>-1e-12
    return np.array([[v.mean(),*(np.bincount(rank,weights=v)/len(y))] for v in (excess,binary,spread)])


def partition(pilot):
    w,_,s = load()
    fit,truth = samples(TEST+50,16384)
    x,y = samples(TEST+72+pilot,32768)
    rank = (x>x[:,-1:]).sum(1).clip(max=2)
    data = np.load(HERE/'risk.npz')
    t = TIMES.searchsorted(65536)
    storage = []
    start = time.monotonic()
    for i,seed in enumerate(data['seeds'][:1] if pilot else data['seeds']):
        assert s['seeds'][i+32]==seed
        row = []
        for a in 'NKP':
            j = STAGES.index((65536,a))
            model = unpack(w[a][i+32,t].astype(float),16,10)
            heads,info = fit_decoders(hidden(model,fit),np.eye(10)[truth])
            np.testing.assert_allclose(info,data['fit'][i,j],atol=1e-10)
            scale = data['scores'][i,j,1,1,0]
            h = hidden(model,x)
            row.append([costs(h@model.Wo.T*scale,y,rank),costs(h@heads[1].T,y,rank)])
        storage.append(row)
        if len(storage)%8==0:
            print('loss decomposition through',seed,time.process_time())
    if not pilot:
        np.savez_compressed(HERE/'parts.npz',seeds=data['seeds'],arms=list('NKP'),methods=METHODS[1:],
                            scores=storage,fields=['KL','binary','spread'],ranks=['all','H','mid','L'])
    print('Rowwise KL split and original fit reproduction pass',np.shape(storage))
    print(f'Loss decomposition wall={time.monotonic()-start:.3f}s CPU={time.process_time():.3f}s RSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f}MiB')


def costs_report():
    d = np.load(HERE/'parts.npz')
    x = d['scores']
    show = Pairs(len(x)).show
    print('Exploratory 65536 soft loss in nats on 828172. KL = binary true allocation + conditional wrong spread cost.')
    print('arm method quantity all H mid L')
    for m,name in enumerate(d['methods']):
        for j,f in enumerate(d['fields']):
            for a,arm in enumerate(d['arms']):
                print(arm,name,f,*(f'{v:.7f}' for v in x[:,a,m,j].mean(0)))
            for other in [0,2]:
                delta = x[:,1,m,j]-x[:,other,m,j]
                for k,rank in enumerate(d['ranks']):
                    show(f"K-{d['arms'][other]} {name} {f} {rank}",delta[:,k])


if __name__=='__main__':
    if sys.argv[1] in ('split-pilot','split'):
        partition(sys.argv[1]=='split-pilot')
    elif sys.argv[1]=='parts':
        costs_report()
    elif sys.argv[1]=='report':
        report()
    else:
        assert sys.argv[1] in ('pilot','build')
        build(sys.argv[1]=='pilot')
