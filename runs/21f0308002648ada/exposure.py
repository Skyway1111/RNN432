"""Separate score vulnerability from the sign of an imposed fifth-margin pulse."""
import sys
from time import process_time

import numpy as np

from challenge import B, POSITIONS, compare, draw
from common import ROOT, archive, copies, persist
from probe import forward

COL = "T gross mirrorGross A scaled scaledA even sign5 signInput natural agree reverse".split()


def rows(w,seed,check=False):
    pairs, _, rank, _ = draw(seed)
    x,c = pairs[0]
    rows = np.arange(len(x))
    y,f = rank[:,1],rank[:,4]
    sign = np.sign(x[rows,f]-c[rows,f])
    if check:
        verify = compare(w[0],pairs[0],rank,True,False)[1]
    for m,(a,b) in enumerate(zip(forward(w,x),forward(w,c))):
        a,b = [z[rows,y,None]-z for z in (a,b)]
        adj,sim = abs(np.arange(10)-f[:,None]),abs(b-b[rows,f,None])
        for j in (y,f):
            adj[rows,j] = 20
            sim[rows,j] = np.inf
        pos = np.column_stack([f,rank[:,3],rank[:,5],adj.argmin(1),sim.argmin(1)])
        assert not np.any((a==0)&(np.arange(10)!=y[:,None]))
        assert not np.any((b==0)&(np.arange(10)!=y[:,None]))
        def margin(z):
            t = z[rows[:,None],pos]
            viable = ((z<0).sum(1)[:,None]-(t<0)) == 0
            return t,viable
        l,can_l = margin(a)
        h,can_h = margin(b)
        def pulse(q,side=None):
            lo, hi, u, v = l,h,can_l,can_h
            if side:
                lo,hi,u,v = (z[:,:1] for z in (lo,hi,u,v))
            return .5*(u*((lo+q>0).astype(int)-(lo>0)) + v*((hi>0).astype(int)-(hi-q>0)))
        d = h-l
        amp = abs(d[:,:1])
        if check and m==0:
            np.testing.assert_array_equal(pulse(d).sum(0),verify[:,1])
            np.testing.assert_array_equal(pulse(d[:,:1]).sum(0),verify[:,2])
        yield l,h,can_l,can_h,sign[:,None],d,amp,pulse


def calibrate(blocks):
    # A_j(lambda) is one quarter the number of isolated |margin| / |D| below lambda.
    w0 = archive()
    pieces = [[],[]]
    t = process_time()
    for i,v in enumerate(w0):
        w = copies(v,i)[:2]
        for b in range(blocks):
            for m,(l,h,u,g,sign,d,amp,pulse) in enumerate(rows(w,[5434600,i,b])):
                for margin,valid in ((l,u),(h,g)):
                    r = abs(margin)/np.maximum(amp,1e-200)
                    pieces[m].append(np.where(valid,r,np.inf))
    scales = []
    for x in pieces:
        a = np.concatenate(x)
        loc = int(np.sum(a[:,0]<1))
        v = np.partition(a,[loc-1,loc],axis=0)[loc-1:loc+1].mean(0)
        v[0] = 1
        assert np.isfinite(v).all()
        scales.append(v)
        print("target cases",loc,"scales",v,"CPU",process_time()-t)
    persist("exposureFit",scales=np.stack(scales),n=B*blocks)


def measure(w,seed,scales,check=False):
    out = []
    for m,(l,h,u,v,sign,d,amp,pulse) in enumerate(rows(w,seed,check)):
        original = d[:,:1]
        t, r = pulse(original),pulse(-original)
        # The pulse under a rival sign always acts on the original fifth margin.
        t5 = pulse(amp*np.sign(d),True)
        simple = pulse(amp*sign,True)
        lam = scales[m]
        a, b = pulse(original*lam),pulse(-original*lam)
        values = np.stack(np.broadcast_arrays(t,abs(t),abs(r),.5*(abs(t)+abs(r)),a,.5*(abs(a)+abs(b)),
                          .5*(t+r),t5,simple,pulse(d),np.sign(d)==np.sign(original),r),-1)
        out.append(values.sum(0))
    return np.array(out)


def acquire(lo,hi,blocks):
    with np.load(ROOT/"exposureFit.npz") as z:
        scale = z["scales"]
    w0 = archive()
    data = []
    t = process_time()
    for i in range(lo,hi):
        w = copies(w0[i],i)[:2]
        data.append(np.sum([measure(w,[5434601,i,b],scale) for b in range(blocks)],0))
        if (i+1)%8 == 0:
            print(i+1,"exposure CPU",round(process_time()-t,2))
    persist(f"exposure{lo}",totals=np.array(data),starts=np.arange(lo,hi),scales=scale,fields=np.array(COL),n=B*blocks)


def report():
    from report import bands,ratio
    with np.load(ROOT/"exposureFit.npz") as z:
        scale = z["scales"]
        print("\nDisjoint exposure calibration n",z["n"],scale)
    data = []
    for i in range(0,192,48):
        with np.load(ROOT/f"exposure{i}.npz") as z:
            np.testing.assert_array_equal(scale,z["scales"])
            np.testing.assert_array_equal(z["starts"],np.arange(i,i+48))
            n = int(z["n"])
            data.append(z["totals"]/n*1000)
    a = np.concatenate(data)
    print("K=1 signed-pulse challenge n per learner",n,"x1000, agree per thousand")
    print(POSITIONS,COL)
    print(a.mean(0))
    x = dict(zip(COL,np.moveaxis(a,-1,0)))
    tests = {}
    t,avail = x["T"],x["A"]
    for j in (1,3):
        name = POSITIONS[j]
        tests["A "+name+" - 2 A5"] = avail[:,:,j]-2*avail[:,:,0]
        tests["T5 - scaled "+name] = t[:,:,0]-x["scaled"][:,:,j]
        print(name,"A/A5",ratio(avail[:,:,j],avail[:,:,0]),"scaled A/A5",ratio(x["scaledA"][:,:,j],avail[:,:,0]))
        print(name,"signed/T5 vulnerability-adjusted ratio",
              quotient(t[:,:,j],avail[:,:,j],t[:,:,0],avail[:,:,0]))
    tests["simple - .80 T5"] = x["signInput"][:,:,0]-.8*t[:,:,0]
    bands(tests,5438013,"exploratory challenge",True)
    print("Input sign and oracle amplitude / own T5",ratio(x["signInput"][:,:,0],t[:,:,0]))


def quotient(a,b,c,d):
    from report import boot
    f = lambda x: x[...,0]*x[...,3]/(x[...,1]*x[...,2])
    x = np.stack([a,b,c,d],2)
    return np.stack([f(x.mean(0)),*np.quantile(f(boot(x,5438013)),[.025,.975],axis=0)],1)


def pilot():
    with np.load(ROOT.parents[1]/"data"/"terminals.npz") as z:
        w = copies(z["W"][0],0,5439060)[:2]
    measure(w,5439061,np.ones((2,5)),True)
    t = process_time()
    for i in range(4):
        m = measure(w,[5439062,i],np.ones((2,5)))
        np.testing.assert_array_equal(m[:,:,0],m[:,:,4])
    print("T5 and rival swap exact vs independent path, CPU per 32768",process_time()-t)


if __name__=="__main__":
    {"pilot":pilot,"fit":calibrate,"test":acquire,"report":report}[sys.argv[1]](*map(int,sys.argv[2:]))
