"""Feasibility with stricter or looser interventions. Analytical order and arrival obstructions."""
from copy import copy
from io import BytesIO
import sys
from time import process_time

import numpy as np

from data import HERE,ROOT,Network,draw,models
from exact import Case,dyadic,no,static_coeffs,yes
from run import save
from solve import Hull,Query

TYPES = ('offset','unchanged D','unchanged mask','free','pair only','high order max <=0',
         'low order max <=0','positive prefix arrival max <=0','negative prefix arrival max <=0')


def axes(case,r):
    """Upper support for each pair of opposite-label margins needs only the two ends."""
    def maximum(a,b):
        total = 0
        for c,z,t in zip(case.coef,case.z,r):
            def item(s):
                return c*(max(z[a]+s,0)-max(z[b]+s,0))
            total += max(item(-t),item(t))
        return total
    return [maximum(a,b) <= 0 for a,b in [(0,2),(3,1),(0,1),(3,2)]]


def paironly(case,net,v,r,delta):
    p = copy(case)
    n = copy(net)
    a,b = p.labels[:2]
    p.o = [p.o[a],p.o[b]]
    p.labels = p.opp = [0,1,1,0]
    p.rivals = [1,0,0,1]
    p.base = [case.base[j] for j in case.pair]
    p.pair = list(range(4))
    n.O = net.O[[a,b]]
    q = Query(p,n,v,delta,r,511)
    proof = q.query(None,None)
    sign,value,_ = p.check(r,BytesIO(proof))
    return sign


def bounds(case,r,kind):
    lo,hi = [],[]
    for z,t in zip(case.z,r):
        a,b,c,d = [int(v>0) for v in z]
        if (kind==0 and a+b+c+d != 4) or (kind==1 and a-b-c+d != 0):
            lo.append(0)
            hi.append(0)
        else:
            lo.append(max([-t,*[-v for v in z if v>0]]))
            hi.append(min([ t,*[-v for v in z if v<=0]]))
    return lo,hi


def signed_check(case,lo,hi,kind,f):
    y,k = dyadic(f)
    q = 1<<k
    assert all(-q <= j <= q for j in y)
    t = [a*(h if a>=0 else -l) for a,l,h in zip(y,lo,hi)]
    for z,j in zip(case.z,t):
        original = [max(0,x)*q for x in z]
        changed = [max(0,x*q+j) for x in z]
        delta = [u-v for u,v in zip(changed,original)]
        assert all((u>0)==(v>0) for u,v in zip(changed,original))
        if kind==0:
            assert len(set(delta))==1
        if kind<=1:
            assert delta[0]-delta[1]-delta[2]+delta[3]==0
    m = case.margins(t,q)
    if kind<=1:
        assert sum(m[j] for j in case.pair) == q*case.d4
    return min(m)/(q*case.den)


def flat(case,net,v,r,kind):
    """Optimize a cell. Closed support suffices for an impossibility proof. Contract positive shifts."""
    lo,hi = bounds(case,r,kind)
    def unit(i):
        return i/(1<<case.E)
    l,h = np.array(list(map(unit,lo))),np.array(list(map(unit,hi)))
    gates = np.arange(len(l))
    owner = np.r_[gates,gates]
    z = np.maximum(v[:,owner]+np.r_[l,h],0.)
    coef = net.O[case.opp]-net.O[case.rivals]
    values = coef[:,owner]*np.repeat(z,len(net.O)-1,axis=0)
    lp = Hull(values/max(abs(values).max(),1.e-15),owner,len(l)).get()
    if lp is None:
        return 0,None
    objective,x,y = lp
    if objective < 1.e-7:
        ind = np.flatnonzero(y>1.e-12)
        if len(ind):
            for w in (y[ind],np.ones(len(ind))):
                if case.bound(lo,hi,ind,w)<=0:
                    return -1,no(ind,w)
    t = x[:len(l)]*l+x[len(l):]*h
    extent = np.where(t>=0,h,-l)
    frac = np.clip(np.divide(t,extent,out=np.zeros_like(t),where=extent>0),-1,1)
    for amount in (1.-1.e-8,1.-1.e-12,1.-2.**-52):
        f = amount*frac
        if signed_check(case,lo,hi,kind,f)>0:
            return 1,yes(f)
    return 0,None


def sample(j,w,sign,base,q,box=8):
    net = Network(w)
    coeff = static_coeffs(w)
    z,delta = net.prepare(q)
    out = np.zeros((len(z),len(TYPES)),np.int8)
    fixed = np.zeros((len(z),16))
    for i,v in enumerate(z):
        if base[i]:
            out[i,:5] = 1
            continue
        case = Case(coeff,q[0][i,0],q[1][i],q[2][i])
        r = case.radius(box)
        out[i,3] = sign[i]
        cuts = axes(case,r)
        out[i,5:] = cuts
        if sign[i] == -1:
            out[i,:3] = -1
            out[i,4] = -1 if any(cuts) else paironly(case,net,v,r,delta[i]*box/8)
        else:
            assert sign[i]==1 and not any(cuts)
            out[i,4] = 1
            for kind in range(3):
                if kind < 2 and case.d4 <= 0:
                    out[i,kind] = -1
                    continue
                answer,proof = flat(case,net,v,r,kind)
                out[i,kind] = answer
                if answer==1:
                    out[i,kind:3] = 1
                    if kind<=1:
                        f = np.frombuffer(proof[1:],dtype='<f8')
                        lo,hi = bounds(case,r,kind)
                        true = signed_check(case,lo,hi,kind,f)
                        assert true > 0
                        fixed[i] = f
                        t = f*np.where(f>=0,[a/(1<<case.E) for a in hi],[-a/(1<<case.E) for a in lo])
                        before = net.live(v)
                        after = net.live(v,t)
                        a,b = case.labels[:2]
                        d = np.array([1,-1,-1,1])
                        assert abs(d@(before[:,a]-before[:,b])-d@(after[:,a]-after[:,b])) < 1.e-8
                        assert np.array_equal(after.argmax(1),case.labels)
                    break
    for i in range(4):
        assert not ((out[:,i]>0)&(out[:,i+1]<0)).any()
    return out,fixed


def describe(a,base,final):
    g = ~base&final
    print(TYPES)
    print('success by mode, last four columns are pair obstruction flags')
    print('counts',(a>0).sum((0,1)),'unknowns',(a[:,:,:5]==0).sum((0,1)))
    print('rates',(a>0).mean((0,1)))
    if g.any():
        print('G',(a[g]>0).mean(0),'n',g.sum())
    print('among all feasible native repairs',(a[(a[:,:,3]>0)&~base]>0).mean(0))
    print('Among full failures, pair feasible, any order impossible, any arrival impossible, either, neither yet impossible for pair')
    for population in [a[:,:,3]<0,(a[:,:,3]<0)&g]:
        f = a[population]
        order = (f[:,5:7]>0).any(1)
        arrival = (f[:,7:9]>0).any(1)
        print(len(f),*[k.sum() for k in [(f[:,4]>0),order,arrival,order|arrival,~order&~arrival&(f[:,4]<0)]])


def run(mode,n,base_name='main',col=1,age=0,mult=8):
    seeds,weights = models()
    with np.load(HERE/(base_name+'.npz')) as f:
        stats = f['stats'][:n]
        sign = f['counts'][:n,:,col,0]
    base,final = stats[:,:,col,0],stats[:,:,-1,0]
    start = process_time()
    output = []
    for j,w in enumerate(weights[:n,age]):
        q = draw(ROOT+(4000 if base_name=='repeat' else 0)+j,64)
        output.append(sample(j,w,sign[j],base[j],q,mult))
        if j%32==31 or j==n-1:
            print(mode,'through',j,'CPU',round(process_time()-start,2),flush=True)
    a,t = map(np.array,zip(*output))
    describe(a,base,final)
    if len(seeds)==n:
        save(HERE/(mode+'.npz'),flags=a,fixed=t,native=base,final=final)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv)>1 else 'restrict'
    if 'report' in sys.argv:
        with np.load(HERE/(mode+'.npz')) as z:
            describe(z['flags'],z['native'],z['final'])
    else:
        args = {'restrict':('main',1,0,8),'rsmall':('main',0,0,1),'rrepeat':('repeat',1,0,8),
                'rmid':('main',4,1,8),'rfinal':('main',5,2,8)}
        run(mode,3 if 'quick' in sys.argv else 304,*args[mode])
