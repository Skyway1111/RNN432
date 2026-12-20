"""Independent extended-precision quartet counts and direct enumeration of subset sums."""
from fractions import Fraction
from itertools import combinations
from types import SimpleNamespace
from time import process_time, monotonic
import sys

import numpy as np

from bounds import spans
from cases import GROUPS, HERE, Net, Prefix, ROOT, Data, rng, weights
from score import META, TEST, SMALL, test
from study import unpack

LD = np.longdouble


def spectrum(net):
    mod = 2**55+7
    count = 0
    for j,k in combinations(range(len(net.O)-1),2):
        v = [Fraction(abs(float(a))) * (Fraction(float(b))-Fraction(float(c)))
             for a,b,c in zip(net.a,net.O[j],net.O[k])]
        scale = max(x.denominator for x in v)
        s = np.zeros(2**len(v),dtype=np.int64)
        for i,c in enumerate(v):
            n = 2**i
            s[n:2*n] = s[:n]+int(c*scale)%mod
        # Distinct integer sums even after reduction suffice (no modulo wrap in additions).
        s %= mod
        s.sort()
        assert not (s[1:]==s[:-1]).any()
        count += 1
    return count


def forward(w, obs, hl):
    d = 4 if len(w)==32 else 16
    u,r,o = np.split(w.astype(LD), [d,d+d*d])
    r,o = r.reshape(d,d),o.reshape(-1,d)
    h = np.zeros((*obs.shape[:2],d),dtype=LD)
    for x in obs.transpose(2,0,1):
        h = np.maximum(x[:,:,None]*u + h@r.T,0)
    base = h@r.T
    pre = base[:,:,None,:]+hl[:,None,:,None]*u
    return h,base,pre.reshape(len(obs),4,d),u,o


def evaluate(pre,o,y):
    out = np.maximum(0.,pre)@o.T
    ix = np.arange(len(pre))[:,None],np.arange(4),y
    margin = out[ix][:,:,None]-out
    margin[ix] = np.inf
    return (margin>0.).all((1,2)), margin


def quota(r,u,o,m,s,labels,gaps):
    # Work in input threshold coordinates, unlike the drive-space implementation.
    knot = -r/u
    span = np.abs(knot[:,0]-knot[:,1])
    left = np.maximum(-span,s[:,None]-knot.min(1))
    right = np.minimum(span,m[:,None]-knot.max(1))
    immobile = (left>0.) | (right<0.)
    x = np.where(immobile,0.,-u*left)
    y = np.where(immobile,0.,-u*right)
    a,b = labels[:,:2].T
    idx = np.arange(len(a))
    legal = np.ones(len(a),bool)
    for k in (0,1):
        active = (u>0.) if k==0 else (u<0.)
        # The two correct-vs-other margins add to a shift-invariant difference.
        legal &= (gaps[idx,k,labels[:,k+2]]+gaps[idx,k+2,labels[:,k]])>0
        for i in (k,k+2):
            # For each rival, maximize independently over both ends of each interval.
            for j in range(len(o)):
                alpha = (o[labels[:,i]]-o[j])*active
                limit = np.maximum(alpha*x,alpha*y).sum(1)
                legal &= gaps[:,i,j]+limit>0.
    return legal


def validate(w,seed,rule,reference,expected,counts,final):
    data = Data(seed,counts,3 if len(w[0])==32 else 10)
    q = counts[0]
    p = data.p[:q].astype(LD)
    hl = data.hl.astype(LD)
    col = np.arange(q)
    order = np.argpartition(-p,1,axis=1)[:,:2]
    a,b = order.T
    m,s = p[col,a],p[col,b]
    assert (hl[:,0]>m).all() and (m>s).all() and (s>hl[:,1]).all()
    partner = p.copy()
    partner[col,a],partner[col,b] = s,m
    obs = np.stack((p,partner),axis=1)
    labels = np.stack((a,b,b,a),axis=1)
    h,r,v,u,o = forward(w[0],obs,hl)
    W,gaps = evaluate(v,o,labels)
    if final:
        _,_,vf,_,of = forward(w[-1],obs,hl)
        F = evaluate(vf,of,labels)[0]
    else:
        F = W
    beta = rule.beta.astype(LD)
    feat = np.c_[(h[:,0]+h[:,1])/2,np.abs(h[:,0]-h[:,1]),np.ones(q)]
    t = rule.dose*np.tanh(feat@beta)*np.abs(r[:,0]-r[:,1])
    P = evaluate(v+t[:,None,:],o,labels)[0]
    for actual,slot in ((W,0),(P,1),(F,5)):
        np.testing.assert_array_equal(actual,np.unpackbits(reference[slot]).astype(bool))
    G = F & ~W
    support = quota(r[G],u,o,m[G],s[G],labels[G],gaps[G])
    assert support.sum() <= expected
    return np.array([q,G.sum(),support.sum(),expected, (P & G).sum()])


def extra_span(net,seed):
    g = rng(seed,87)
    for k in range(4):
        x = g.normal(size=(256,len(net.O)-1))
        if k:
            x *= np.exp2(g.integers(-5*k,5*k,x.shape))
            x[:64,-1] = g.choice([-1.,1.],64)*2.**(5*k+4)
        p = Prefix(net,x)
        if spans(net,SimpleNamespace(p=x),p):
            return k
    return -1


def check(group,count=None):
    ids,ws = weights(group)
    with np.load(HERE/f'fit_{group}.npz') as z:
        fits = dict(z)
    with np.load(HERE/f'test_{group}.npz') as z:
        raw = dict(z)
    tic,wall = process_time(),monotonic()
    assert np.finfo(LD).eps < np.finfo(float).eps
    n = count or len(ws)
    rows,distinct,miss = [],0,[]
    for j in range(n):
        seed = ROOT+GROUPS[group][0]+j
        rules = unpack(fits,j)
        net = Net.read(ws[j,0])
        distinct += spectrum(net)
        if not raw['span'][j].all():
            k = extra_span(net,seed+4000)
            miss.append((int(ids[j]),k))
        expected = raw['meta'][j,0,META.index('supportG')]
        rows.append(validate(ws[j],seed+2000,rules['P'],raw['joint'][j,0],expected,
                             SMALL if group=='S' else TEST,group!='C'))
        # Extra complete checks of native edits, swapping, gradients and D on both input panels.
        if j in (0,n-1,n//2):
            checked = test(ws[j],seed-ROOT,rules,group,audit=True)
            for key,value in checked.items():
                np.testing.assert_array_equal(value,raw[key][j],err_msg=key)
        if (j+1)%32==0 or j+1==n:
            print('verified',group,j+1,'CPU %.3f wall %.3f'%(process_time()-tic,monotonic()-wall),flush=True)
    print('FP80 W,P,F bitmask parity, q / G / independent support / guarded / P G hits',
          np.sum(rows,0).astype(int),'jump sets direct',distinct,'span supplements (k>=0 proves full)',miss)


if __name__=='__main__':
    check(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
