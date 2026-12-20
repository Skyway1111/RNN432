"""Split the fifth margin into target and own relative to a common score change."""
import sys
from time import process_time

import numpy as np

from common import ROOT, copies, persist
from probe import BLOCK, forward, geometry, learners

BASE = ["eight mean","eight median","third","fourth","strongest","first"]
COL = ["delta","Sh5","grossSh5","own","target","grossOwn","grossTarget","rmsOwn2","rmsTarget2"]


def split(a,b,rank,check):
    n = len(a)
    i = np.arange(n)
    y,f = rank[:,1],rank[:,4]
    d = b-a
    slots = rank[:,[0,2,3,5,6,7,8,9]]
    z = d[i[:,None],slots]
    strongest = b[i[:,None],slots].argmax(1)
    other = np.column_stack([z.mean(1),np.median(z,1),z[:,1],z[:,2],z[i,strongest],z[:,0]])
    u = other-d[i,f,None]
    t = d[i,y,None]-other
    l = (a[i,y]-a[i,f])[:,None]
    h = (b[i,y]-b[i,f])[:,None]
    fail = lambda m: (m<0)|((m==0)&(y[:,None]>f[:,None]))
    def rest(m):
        mask = m.copy()
        mask[i,f] = -np.inf
        return (mask.argmax(1)==y)[:,None].astype(int)
    g0, g1 = rest(a),rest(b)
    delta = g1*(~fail(h))-g0*(~fail(l))
    j = (fail(l).astype(int)-fail(h))*(g0+g1)*.5
    # Within each old/new setting of all other margins, swap the two components in both orders.
    own = (fail(l).astype(int)-fail(l+u)+fail(l+t)-fail(h))*((g0+g1)*.25)
    target = j-own
    if check:
        np.testing.assert_allclose(l+t+u,np.broadcast_to(h,u.shape),atol=1e-10)
        np.testing.assert_array_equal(delta[:,0],(b.argmax(1)==y).astype(int)-(a.argmax(1)==y))
        np.testing.assert_array_equal(target,(fail(l).astype(int)-fail(l+t)+fail(l+u)-fail(h))*((g0+g1)*.25))
        np.testing.assert_array_equal(own+target,np.broadcast_to(j,own.shape))
    return np.stack(np.broadcast_arrays(delta,j,abs(j),own,target,abs(own),abs(target),u*u,t*t),2)


def trial(w,seed,check=False):
    x = np.random.default_rng(seed).standard_normal((BLOCK,10))
    rank,v,f,lower,k,mu = geometry(x)
    center = x.copy()
    i,j = np.where(np.arange(6)<k[:,None])
    center[i,rank[i,4+j]] = mu[i]+1e-8*(v[i,3]-lower[i])*((k[i]-1)/2-j)
    np.testing.assert_array_equal(np.argsort(-center,1),rank)
    out = []
    for a,b in zip(forward(w,x),forward(w,center)):
        terms = split(a,b,rank,check)
        out.append([terms.sum(0),terms[k==1].sum(0),terms[k>1].sum(0)])
    return np.array(out)


def acquire(lo,hi,blocks):
    t = process_time()
    open_w,transfer = learners("open"),learners("transfer")
    data = []
    for i in range(lo,hi):
        vals = []
        for key,w in ((5434800,copies(open_w[i],i)[:2]),(5434801,transfer[i:i+1])):
            vals.append(np.sum([trial(w,[key,i,b]) for b in range(blocks)],0))
        data.append(np.concatenate(vals))
        if (i+1)%8==0:
            print(i+1,"anchor CPU",round(process_time()-t,3))
    persist(f"anchor{lo}",values=np.stack(data),n=BLOCK*blocks,starts=np.arange(lo,hi),
            bases=np.array(BASE),fields=np.array(COL))


def report():
    from report import bands, ratio
    rows = []
    for i in range(0,192,48):
        with np.load(ROOT/f"anchor{i}.npz") as z:
            np.testing.assert_array_equal(z["starts"],np.arange(i,i+48))
            n = int(z["n"])
            rows.append(z["values"]*1000/n)
    val = np.concatenate(rows)
    print("\nNested margin decomposition n",n,"columns for open .002/.004 then fresh clean")
    for h,name in enumerate(("all","K=1","K>1")):
        a = val[:,:,h]
        print(name,"per 1000 original histories, Sh5",a[:,:,0,1].mean(0),"gross Sh5",a[:,:,0,2].mean(0))
        for j,label in enumerate(BASE):
            z = a[:,:,j]
            print(label,"own",z[:,:,3].mean(0),"target",z[:,:,4].mean(0),"own / Sh5",ratio(z[:,:,3],z[:,:,1]).round(4).tolist())
    tests = {s:val[:,:,0,j,3]-.6*val[:,:,0,j,1] for j,s in enumerate(BASE[:3])}
    bands(tests,5438015,"own versus 60% Sh5")


def pilot():
    with np.load(ROOT.parents[1]/"data"/"terminals.npz") as z:
        w = copies(z["W"][0],0,5439080)
    trial(w,5439081,True)
    t = process_time()
    for i in range(4):
        trial(w,[5439082,i])
    print("All nested sums and input ranks OK, CPU per 65536",process_time()-t)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="report":
        report()
    else:
        acquire(*map(int,sys.argv[1:]))
