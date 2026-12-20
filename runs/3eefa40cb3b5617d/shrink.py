"""New position-holdout samples. A motivated the quarter-dose forecast tested on B and C."""
import sys
from time import process_time
import numpy as np

from cases import GROUPS, HERE, ROOT, Net, strict, weights
from learn import linear
from pairs import ARMS, TABLE, Signals, TEST, schedule, subset
from study import assemble, save
from report import boot, estimates, load

NAMES = ('W','P','quarter','half','rank','rankQuarter','lookup','prior','fraction','minDose','tied')


def predict(data, net, f, idx):
    p = Signals(net, data.p)
    z = data.inputs(p, net)
    def dose(arm):
        return f['valid'][idx, ARMS.index(arm), 1]

    def apply(arm):
        return dose(arm)*p.box*np.tanh(linear(p.features(arm),f[arm][idx]))

    a = apply('P')
    b = apply('rank')
    c = apply('fraction')
    excluded = f['cut'][idx]
    observed = np.triu(~excluded,1)
    codes = TABLE[observed]
    prior = np.eye(36)[codes].mean(0)
    assert len(codes)==27
    baseline = dose('lookup')*p.box*np.tanh(linear(prior,f['lookup'][idx]))
    changes = dict(P=a,quarter=.25*a,half=.5*a,rank=b,rankQuarter=.25*b,lookup=apply('lookup'),
                   prior=baseline,fraction=c)
    # Match against the smaller of the two per-prefix Euclidean lengths (raw drives).
    amp = lambda x: np.linalg.norm(x,axis=1,keepdims=True)
    changes['minDose'] = a*np.minimum(1.,amp(c)/np.maximum(1.e-50,amp(a)))
    out = {'W':np.maximum(0.,z)@net.O.T}
    for name,t in changes.items():
        out[name] = np.maximum(0.,z+t[data.owner])@net.O.T
    model = Net(net.a,net.R+dose('tied')*f['tied'][idx].T,net.O)
    out['tied'] = model.feed(data.full())@model.O.T
    return out


def sample(group,count=None):
    ids,ws = weights(group)
    with np.load(HERE/f'pairs_{group}.npz') as z:
        f = dict(z)
    np.testing.assert_array_equal(ids,f['ids'])
    runs = []
    now = process_time()
    for j in range(count or len(ids)):
        seed = ROOT+4000+GROUPS[group][0]+j
        excluded = schedule(seed)
        np.testing.assert_array_equal(excluded,f['cut'][j])
        data = subset(seed,170,TEST,excluded,True)
        out = predict(data,Net.read(ws[j,0]),f,j)
        y = data.truth()
        rank = data.sample_rank()
        q,i,jj = TEST
        items = []
        for name in NAMES:
            v = out[name]
            win = strict(v[:4*q],y[:4*q])
            good = v[4*q:4*q+i].argmax(1)==y[4*q:4*q+i]
            second = v[-jj:].argmax(1)==y[-jj:]
            items.append([win.sum(),good.sum(),second.sum(),(good & (rank==1)).sum(),(good & (rank==3)).sum()])
        runs.append(dict(ids=ids[j],scores=np.array(items),sizes=np.array([q,i,jj,(rank==1).sum(),(rank==3).sum()])))
    print('shrink',group,len(runs),'CPU',round(process_time()-now,3))
    if count is None or (HERE/f'shrink_{group}.npz').exists():
        save(HERE/f'shrink_{group}.npz',assemble(runs),count)


def report(group):
    s = load('shrink',group)
    print('Excluded pairs in a new panel',group,len(s['ids']),'Y I J last1 last3')
    for name,row in zip(NAMES,s['scores'].sum(0)):
        print(f'{name:16}',(row/s['sizes'].sum(0)).round(6))
    if group!='BC':
        return
    rows = {}
    for arm,ref in [('P','W'),('quarter','W'),('quarter','P'),('half','W'),('P','tied'),
                    ('rankQuarter','W'),('prior','lookup'),('prior','W'),('tied','W')]:
        diff = s['scores'][:,NAMES.index(arm)]-s['scores'][:,NAMES.index(ref)]
        for k,suffix in enumerate(('Y','I','J','last1','last3')):
            rows[f'{arm}-{ref} {suffix}'] = diff[:,k],s['sizes'][:,k]
    val,dist = estimates(list(rows.values()),boot('BC',5509013))
    print('B+C forecast check, pointwise stratified intervals')
    for key,t,(l,h) in zip(rows,val,np.quantile(dist,[.025,.975],axis=0).T):
        print(f'{key:24} {t: .7f} [{l: .7f}, {h: .7f}]')


if __name__=='__main__':
    if sys.argv[1]=='report':
        for g in ('A','B','C','BC'):
            report(g)
    else:
        sample(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
