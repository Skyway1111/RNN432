"""Explore ordinary vs rank-specific exposure in the fully tied recurrent update."""
import sys
from resource import getrusage, RUSAGE_SELF
from time import process_time
import numpy as np

from cases import Data, GROUPS, HERE, ROOT, Net, rng, strict, weights
from learn import Learner, TRAIN
from report import boot, estimates, load
from study import assemble, save, unpack

NAMES = ('W', 'tied', 'split', 'ordinary', 'iidR')
COUNTS = (2048,8192,1024)


def replace(net,i,rules,verify):
    learner = Learner(net,ROOT+i,ROOT+1000+i,ROOT+4000+i)
    if verify:
        ref = learner.fit('tied')
        np.testing.assert_array_equal(ref.beta,rules['tied'].beta)
        assert ref.dose == rules['tied'].dose and ref.step == rules['tied'].step
    # Keep magnitudes, arrival positions and all other examples fixed. Half of the 48 bonus rows
    # exchange the final and third largest values. They are now conditional last-third examples.
    n = TRAIN[-1]
    s = learner.x[:,-n:]
    q = s[:,:n//2]
    rank = q.argsort(2)
    assert (rank[:,:,-2]==9).all()
    a,b = np.indices(q.shape[:2])
    j = rank[:,:,-3]
    q[a,b,j],q[:,:,-1] = q[:,:,-1].copy(),q[a,b,j]
    assert (q.argsort(2)[:,:,-3]==9).all()
    learner.y[:,-n:] = s.argsort(2)[:,:,-2]
    split = learner.fit('tied')
    s[:] = rng(ROOT+i,25).standard_normal(s.shape)
    learner.y[:,-n:] = s.argsort(2)[:,:,-2]
    ordinary = learner.fit('tied',lam=(.2,.64,.16))
    return split,ordinary


def evaluate(net,final,data,rules):
    x = data.full()
    predictions = {}
    for name in NAMES:
        model = net if name=='W' else rules[name].edited(net)
        predictions[name] = model.feed(x)@net.O.T
    q,i,j = data.counts
    y = data.truth()
    rank = data.sample_rank()
    Y = {a:strict(p[:4*q],y[:4*q]) for a,p in predictions.items()}
    G = ~Y['W'] & strict(final.feed(x[:4*q])@final.O.T,y[:4*q])
    bins = []
    for name in NAMES:
        p = predictions[name]
        iid = p[4*q:4*q+i].argmax(1)==y[4*q:4*q+i]
        second = p[-j:].argmax(1)==9
        hist = np.bincount(rank[iid],minlength=11)[1:]
        bins.append(np.r_[Y[name].sum(),iid.sum(),second.sum(),(Y[name]&G).sum(),hist])
    return dict(counts=np.array(bins),totals=np.r_[q,i,j,G.sum(),np.bincount(rank,minlength=11)[1:]])


def run(group,count=None):
    ids,ws = weights(group)
    f = load('fit',group)
    np.testing.assert_array_equal(f['ids'],ids)
    out = []
    start = process_time()
    n = count or len(ids)
    for j in range(n):
        net,final = Net.read(ws[j,0]),Net.read(ws[j,-1])
        i = GROUPS[group][0]+j
        rules = unpack(f,j)
        split,regular = replace(net,i,rules,j==0)
        rules.update(split=split,ordinary=regular)
        data = Data(ROOT+5000+i,COUNTS,10,100)
        stat = evaluate(net,final,data,rules)
        stat.update(ids=ids[j], split=split.beta, ordinary=regular.beta,
                    valid=np.array([[r.step,r.dose,*r.score] for r in (split,regular)]))
        out.append(stat)
        if (j+1)%16==0 or j+1==n:
            print('native',group,j+1,'CPU %.3f RSS KiB %d'%(process_time()-start,getrusage(RUSAGE_SELF).ru_maxrss),flush=True)
    path = HERE/f'native_{group}.npz'
    if count is None or path.exists():
        save(path,assemble(out),count)


def report(group):
    out = load('native',group)
    x,den = out['counts'],out['totals']
    print('native',group,len(x),'Y I J Ghit last 1..10')
    for a,v in zip(NAMES,x.sum(0)):
        print(a,(v/den.sum(0)).round(6))
    if group!='AB':
        return
    rows = {}
    for a,b in [('split','W'),('ordinary','W'),('split','tied'),('ordinary','tied'),
                ('split','iidR'),('ordinary','iidR'),('tied','iidR')]:
        diff = x[:,NAMES.index(a)]-x[:,NAMES.index(b)]
        for k,key in enumerate(('Y','I','J','Ghit','rank1','rank2','rank3')):
            rows[f'{a}-{b} {key}'] = diff[:,k],den[:,k]
    est,dist = estimates(list(rows.values()),boot('AB',5509015))
    print('pointwise paired 95% intervals')
    for name,v,(l,h) in zip(rows,est,np.quantile(dist,[.025,.975],axis=0).T):
        print(f'{name:25} {v: .7f} [{l: .7f}, {h: .7f}]')


if __name__=='__main__':
    if sys.argv[1]=='report':
        for group in ('A','B','AB'):
            report(group)
    else:
        run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
