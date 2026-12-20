"""Exploratory generalization beyond the 27 unordered position pairs used in calibration."""
import sys
from resource import RUSAGE_SELF, getrusage
from time import monotonic, process_time

import numpy as np

from cases import Data, GROUPS, HERE, Net, Prefix, ROOT, rng, strict, weights
from learn import Cal, Learner, STEPS, TRAIN, VALID, perf, reshape_rows, rms
from study import assemble, save

TEST = (2048,8192,1024)
ARMS = ('P','fraction','phase','rank','occupancy','lookup','tied')
CONTROLS = ARMS[1:-1]
NAMES = ('W', *ARMS, *(f'{arm}_{variant}' for arm in CONTROLS for variant in ('Pmin','Rmin','sign')))
TABLE = np.zeros((9,9), int)
TABLE[np.triu_indices(9,1)] = np.arange(36)


class Signals(Prefix):
    def features(self, arm):
        if arm=='occupancy':
            return np.eye(9)[self.positions].sum(1)
        if arm=='lookup':
            return np.eye(36)[TABLE[tuple(self.positions.T)]]
        return super().features(arm)


def schedule(seed):
    u = rng(seed,100).permutation(9)
    a = np.zeros((9,9),bool)
    a[u,np.roll(u,1)] = True
    h = a | a.T
    assert (h.sum(0)==2).all()
    return h


def subset(seed, stream, counts, excluded, hold):
    """Randomize only the assignment of prefix values to positions until the requested edge is drawn."""
    d = Data(seed,counts,10,stream)
    g = rng(seed,stream+4)
    idx = np.arange(len(d.p))
    while len(idx):
        pair = d.p[idx].argsort(1)[:, -2:]
        idx = idx[excluded[tuple(pair.T)] != hold]
        if len(idx):
            d.p[idx] = g.permuted(d.p[idx],axis=1)
    return d


def cal(net, seed, stream, counts, excluded):
    data = subset(seed,stream,counts,excluded,False)
    p = Signals(net,data.p)
    assert not excluded[tuple(p.positions.T)].any()
    z = data.inputs(p,net)
    return Cal(data,p,data.full(),z,np.maximum(z,0.),data.truth())


class PairLearner(Learner):
    def __init__(self, net, seed, excluded):
        self.net, self.steps, self.counts = net, STEPS, TRAIN
        train = self.train = cal(net,seed,110,tuple(x*STEPS for x in TRAIN),excluded)
        valid = self.valid = cal(net,seed,120,VALID,excluded)
        self.base = perf(valid.h@net.O.T, valid.y, VALID)
        q,i,j = TRAIN
        self.owner = np.r_[np.arange(q).repeat(4),np.arange(q,q+i+j)]
        a = slice(q*STEPS,(q+i)*STEPS)
        start = train.h[4*q*STEPS:(4*q+i)*STEPS]@net.O.T
        top = np.sort(start,1)[:,-2:]
        self.tau = .2*float(rms(top[:,1]-top[:,0]))
        self.drive = rms(train.p.r[a,0])
        self.rscale = .06*self.drive/(4*rms(train.p.h[a,0])[:,None])
        self.box = reshape_rows(train.p.box, TRAIN, False, STEPS)
        self.y,self.x,self.z = [reshape_rows(a,TRAIN,True,STEPS) for a in (train.y,train.x,train.z)]


def predict(net, p, data, rules, drive):
    z = data.inputs(p,net)
    before = np.maximum(z,0.)@net.O.T
    t = {a:r.shift(p) for a,r in rules.items() if a != 'tied'}
    P = t['P']
    amp = lambda v: np.sqrt(((v/drive)**2).mean(1,keepdims=True))
    m = amp(P)
    for a in CONTROLS:
        s = amp(t[a])
        common = np.minimum(s,m)
        t[a+'_Pmin'] = P*(common/np.where(m==0.,1.,m))
        t[a+'_Rmin'] = t[a]*(common/np.where(s==0.,1.,s))
        t[a+'_sign'] = np.copysign(P,rules[a].shift(p,raw=True))
        np.testing.assert_allclose(amp(t[a+'_Pmin']),amp(t[a+'_Rmin']),atol=1.e-13)
    out = {'W':before}
    for arm, v in t.items():
        assert (abs(v)<=p.box).all()
        out[arm] = np.maximum(z+v[data.owner],0.)@net.O.T
    out['tied'] = rules['tied'].edited(net).feed(data.full())@net.O.T
    return out


def score(net, seed, excluded, rules, drive, hold):
    data = subset(seed,140 if hold else 130,TEST,excluded,hold)
    p = Signals(net,data.p)
    assert (excluded[tuple(p.positions.T)] == hold).all()
    table = TABLE[tuple(p.positions.T)]
    counts = np.bincount(table,minlength=36)
    assert (counts>0).sum() == (9 if hold else 27)
    logits = predict(net,p,data,rules,drive)
    y = data.truth()
    q,i,j = data.counts
    rank = data.sample_rank()
    hist = np.bincount(rank,minlength=11)[1:]
    stats = []
    for name in NAMES:
        z = logits[name]
        win = strict(z[:4*q],y[:4*q])
        good = z[4*q:4*q+i].argmax(1)==y[4*q:4*q+i]
        hit = z[-j:].argmax(1)==y[-j:]
        stats.append(np.r_[win.sum(),good.sum(),hit.sum(),np.bincount(rank[good],minlength=11)[1:]])
    return dict(scores=np.array(stats), hist=hist, pairs=counts)


def run(group, count=None):
    start, wall = process_time(), monotonic()
    dev = group=='dev'
    ids, ww = weights(group)
    n = count or len(ids)
    rows = []
    for j in range(n):
        seed = ROOT+(8100 if dev else 4000+GROUPS[group][0])+j
        net = Net.read(ww[j,0])
        excluded = schedule(seed)
        learner = PairLearner(net,seed,excluded)
        rules = {a:learner.fit(a) for a in ARMS}
        drive = learner.drive
        del learner
        row = assemble([score(net,seed,excluded,rules,drive,hold) for hold in (False,True)])
        row.update(ids=ids[j], valid=np.array([[r.step,r.dose,*r.score] for r in rules.values()]),
                   cut=excluded, **{k:r.beta for k,r in rules.items()})
        rows.append(row)
        if (j+1)%8 == 0 or j+1==n:
            print('pairs',group,j+1,'CPU %.3f wall %.3f RSS KiB %d' %
                  (process_time()-start,monotonic()-wall,getrusage(RUSAGE_SELF).ru_maxrss),flush=True)
    if not dev:
        save(HERE/f'pairs_{group}.npz',assemble(rows),count)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
