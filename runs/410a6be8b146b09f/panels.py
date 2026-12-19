"""Strict eight-corner tests and an independent FP64 recount on ordinary inputs."""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
import torch

from az import field, zoo
from exact import pair, direction
import signs
from stats import agree
from train import GRID

NAMES = ('q','margin','abs','correct','opp','ce','supportCE','tie','strict8','pair8')
Q,ALPHA,ABS,CORRECT,OPP,CE,SUPPORT,TIE,STRICT,PAIR = range(len(NAMES))


@dataclass
class Panel:
    x: np.ndarray
    y: dict
    rows: np.ndarray
    orbit: bool


def panel(n, seed, orbit, count=None):
    base = np.random.default_rng(seed).normal(size=(count or (4096 if orbit else 16384),n))
    x = signs.cubes(base) if orbit else base
    return Panel(x, signs.labels(x), np.arange(len(x)), orbit)


def target(arm):
    k = pair(arm)
    return k if direction(arm)>0 else k[::-1]


def evaluate(p, arm, a):
    y,z = [a.y[k] for k in target(arm)]
    n = a.x.shape[1]
    d = 4 if len(p)==32 else 16
    wi,r,o = field.unpack(p,d,n)
    h = np.maximum(a.x[:, :1]*wi,0)
    for col in a.x[:, 1:].T:
        h = np.maximum(h @ r.T + col[:,None]*wi,0)
    logits = h @ o.T
    g,l = logits[a.rows,y],logits[a.rows,z]
    margin = g-l
    win = logits.argmax(1)
    best = logits[a.rows,win]
    tie = (logits==best[:,None]).sum(1)>1
    mass = logsumexp(logits,axis=1)
    out = [np.sign(margin).mean(), margin.mean(),abs(margin).mean(),(win==y).mean(),
           (win==z).mean(), (mass-g).mean(), (mass-np.logaddexp(g,l)).mean(),tie.mean()]
    if a.orbit:
        out += [((win==y)&~tie).reshape(8,-1).all(0).mean(),
                (margin>0).reshape(8,-1).all(0).mean()]
    else:
        out += [0.,0.]
    return np.array(out), win


@torch.no_grad()
def recount(p, arm, a):
    x = torch.from_numpy(a.x)
    n = x.shape[1]
    d = 4 if len(p)==32 else 16
    net = zoo.initialize(0, (d,n)).double()
    torch.nn.utils.vector_to_parameters(torch.as_tensor(p, dtype=torch.float64),net.parameters())
    _, h = net[0](x[..., None])
    logits = net[1](h[0])
    ref = signs.batch(x)
    y,z = [ref[i] for i in target(arm)]
    only = torch.nn.functional.cross_entropy(logits,y)
    retain = torch.stack([logits[a.rows,y],logits[a.rows,z]],1)
    other = torch.logsumexp(logits,1)-torch.logsumexp(retain,1)
    top = logits.topk(2,1).values
    tie = top[:,0]==top[:,1]
    win = logits.argmax(1)
    delta = retain[:,0]-retain[:,1]
    def mean(x):
        return x.double().mean().item()
    out = [mean(delta.sign()),mean(delta),mean(delta.abs()),mean(win==y),mean(win==z),
           only.item(),mean(other),mean(tie)]
    if a.orbit:
        out += [mean(((win==y)&~tie).view(8,-1).all(0)), mean((delta>0).view(8,-1).all(0))]
    else:
        out += [0.,0.]
    return np.array(out),win.numpy()


def summarize(data, n, t, arms, seed, orbit, audit=2, count=None):
    a = panel(n,seed,orbit,count)
    values, choices = {}, {}
    check,err = 0,0.
    for k in arms:
        vals = []
        winners = []
        for i,p in enumerate(data[k][:,GRID.index(t)]):
            y,win = evaluate(p.astype(float),k,a)
            if i<audit:
                w,idx = recount(p,k,a)
                np.testing.assert_array_equal(win,idx)
                err = max(err,abs(y-w).max())
                check += len(y)
            vals.append(y)
            winners.append(win.astype(np.int8))
        values[k] = np.array(vals)
        choices[k] = np.stack(winners)
    assert err<2e-10
    s = {k:(choices[k[0]]==choices[k[1]]).mean(1) for k in signs.PAIRS
         if k[0] in choices and k[1] in choices}
    return values,s,check,err


def report(data,size,times,b,exact=None,count=None):
    d,n = size
    print('\nPanels size',size,'q, margin, E|gap|, correct, opp, CE, support CE, tie, strict8, '
          'pair8, ratio of mean gap to mean abs gap. Own direction; UV evaluated on PQ.')
    checked,err = 0,0.
    for t,arms in times:
        rows, similar = [],[]
        for seed in (1650110,1650111):
            audit = len(data['P']) if d==4 and t==8192 and seed==1650110 else 2
            z,s,c,mx = summarize(data,n,t,arms,seed,True,audit,count)
            checked += c
            err = max(err,mx)
            rows.append(z)
            similar.append(s)
            print('all signs',seed,t,'PQ correct, q, strict8, pair8',
                  *np.round(((z['P']+z['Q'])*.5).mean(0)[[CORRECT,Q,STRICT,PAIR]],7))
        mean = {k:.5*(rows[0][k]+rows[1][k]) for k in arms}
        for k,v in mean.items():
            ratio = np.divide(v[:,ALPHA],v[:,ABS],where=v[:,ABS]>0,out=np.zeros(len(v)))
            print(k,t,*np.round([*v.mean(0),ratio.mean()],7))
        for key in ('PQ','NZ','LD','UV'):
            if key[0] not in mean or key[1] not in mean:
                continue
            u,v = [mean[k] for k in key]
            z = .5*(u+v)
            if key in similar[0]:
                sm = .5*(similar[0][key]+similar[1][key])
                b.line(key+' choice agreement '+str(t),sm)
            if key=='PQ' or t>=4096:
                for j in (STRICT,PAIR,CORRECT,Q,ALPHA,CE,SUPPORT):
                    b.line(f'{key} {t} {NAMES[j]}',z[:,j])
                b.line(f'{key} {t} own−opp',z[:,CORRECT]-z[:,OPP])
                print('strict8 nonzero seed-arms',key,t,
                      (u[:,STRICT]>0).sum()+(v[:,STRICT]>0).sum(),'/',2*len(u))
            init = data[key[0]][:,0]
            end = [data[k][:,GRID.index(t)] for k in key]
            b.line(key+' displacement sign '+str(t),agree(end[0]-init,end[1]-init))
            b.line(key+' R movement sign '+str(t),
                   agree(*[(a-init)[:,d:d*(d+1)] for a in end]))
        if exact:
            maxvals = np.zeros(4)
            for k,v in mean.items():
                truth = exact[k][:,GRID.index(t)]
                w = truth[:,[0,1,2,3]].copy()
                if direction(k)<0:
                    w[:,:2] *= -1
                    w[:,[2,3]] = w[:,[3,2]]
                maxvals = np.maximum(maxvals,abs(w-v[:,[Q,ALPHA,CORRECT,OPP]]).max(0))
            print('max sign panel vs exact absolute q, margin, correct, opp', *np.round(maxvals,7))
        if t==times[-1][0]:
            for seed in (1650120,1650121):
                v,_,c,mx = summarize(data,n,t,arms,seed,False,2,count)
                checked += c
                err = max(err,mx)
                for key in signs.PAIRS:
                    if key[0] not in v or key[1] not in v:
                        continue
                    z = .5*(v[key[0]]+v[key[1]])
                    print('iid',seed,key,t,'q margin correct opp CE supportCE',
                          *np.round(z.mean(0)[[Q,ALPHA,CORRECT,OPP,CE,SUPPORT]],7))
    print('Torch vs NumPy checked scalars and max discrepancy',checked,err)
