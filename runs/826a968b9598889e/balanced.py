"""Exploratory hard-label pairs matched on both teacher labels and gate counts."""
import sys

import numpy as np
import torch

from base import CUT, POST, ROOT, digest, read, write
from flow import Point, inverse, labels, step
from report import Report, sign
from score import Scores, counts
from surface import inject

torch.set_num_threads(1)
FILE = ROOT/"balanced.npz"
ARMS = ("ordinary", "common", "unit", "omit", "omitNorm", "omitEarly")
FORECAST = ("signed unit", "absolute terms", "full", "early")


def orient(a,b,y,j,d):
    """Per-example signed gradient projected onto d, just j at 9 and 10."""
    da,dr = d[:16],d[16:272].reshape(16,16)
    _,r,o = b.model
    dh = np.zeros_like(a.h[0])
    slopes = []
    for t in range(10):
        dv = dh @ r.T+b.h[t] @ dr.T+a.x[:,t:t+1]*da
        if t>=8:
            slopes.append(dv[:,j])
        dh = dv*a.open[t]
    later = (y[0]-y[1]) @ o
    back = np.stack([((later*b.open[9]) @ r)[:,j],later[:,j]])
    switches = b.open[8:,:,j].astype(float)-a.open[8:,:,j]
    terms = back*switches*slopes
    score = terms.sum(0)
    pattern = abs(switches[0])+2*abs(switches[1])
    groups = 100*pattern+10*y[0].argmax(1)+y[1].argmax(1)
    swap = np.zeros(len(a.x))
    for key in np.unique(groups[pattern>0]):
        rows = np.flatnonzero(groups==key)
        order = rows[score[rows].argsort(kind="stable")]
        half = len(order)//2
        swap[order[:half]] = -1
        swap[order[len(order)-half:]] = 1
        assert swap[order].sum()==0
    return swap, np.stack([score,abs(terms).sum(0)]) @ swap / len(a.x)


def batch(i):
    g = torch.Generator().manual_seed(2035000+i if i>=0 else 2039500-i)
    for _ in range(4):
        x = torch.randn(1024,10,generator=g).double().numpy()
        yield x, labels(x)


def test(i):
    stream = batch(i)
    x,y = next(stream)
    cut,pred = read("cut",i),read("pred",i)
    j = int(read("sites",i)["j"])
    p = inverse(cut["A"][2],CUT)
    direction = pred["hyp"]*p
    a,b = (Point(cut[k][0],x) for k in ("A","B"))
    swap, projected = orient(a,b,y,j,direction)
    z = y[0]
    shift = (z-y[1])*swap[:,None]/2
    mid = z-abs(swap[:,None])*(z-y[1])/2
    da,db = a.back(shift),b.back(shift)
    full = db-da
    mask = np.zeros((10,16))
    mask[8:,j] = 1
    unit = inject(a,b,shift,mask)
    early = inject(a,b,shift,np.roll(mask,-2,axis=0))
    np.testing.assert_allclose(2*(direction @ unit),projected[0],atol=1e-10)
    assert projected[0]>=-1e-12
    factor = -.1*POST[0]/(1-.9**(CUT+1))
    forecast = factor*np.r_[projected,2*(direction @ full),2*(direction @ early)]
    def energy(g):
        return (g*p) @ g
    omit = full-unit
    matched = omit*np.sqrt(energy(full)/energy(omit)) if energy(omit)>0 else omit
    modified = [np.zeros_like(unit),unit,omit,matched,full-early]
    first, dose = [],[]
    ma,mb = a.back(a.p-mid),b.back(b.p-mid)
    for s in (1,-1):
        teach = mid-s*shift
        assert np.all((teach==0)|(teach==1)) and np.all(teach.sum(1)==1)
        ga,gb = a.back(a.p-teach),b.back(b.p-teach)
        np.testing.assert_allclose([ga,gb],[ma+s*da,mb+s*db],atol=2e-12)
        aw = step(cut["A"],ga,0)
        bw = step(cut["B"],gb,0)
        first.append([aw,bw,*[step(cut["B"],mb+s*(da+delta),0) for delta in modified]])
        dose.append([energy(ga),energy(gb),energy(gb-ga),
                     np.sum((aw[0]-cut["A"][0])**2),np.sum((bw[0]-cut["B"][0])**2)])
    state = np.array(first)
    ev = Scores(cut,2036000 if i>=0 else 2039600)
    responses = ev.L(state[:,:,0,None,:])[...,0]
    observed = [[ev.choice(w) for w in branch[:2,0]] for branch in state]
    changes = [np.mean(np.array(observed[0])!=observed[1],axis=1)]
    edits = np.array([counts(observed[1][1],observed[0][1],ev.choice(state[1,k,0]),ev.choice(state[0,k,0]))
                      for k in range(2,len(ARMS)+1)])
    w = state[:,:2].copy()
    for t,(x,y) in enumerate(stream,1):
        for arm in w:
            for k in (0,1):
                v = Point(arm[k,0],x)
                arm[k] = step(arm[k],v.back(v.p-y[0]),t)
    later = ev.L(w[:,:,0,None,:])[:,0,0]
    choices = np.array([[ev.choice(v) for v in arm[:,0]] for arm in w])
    changes.append(np.mean(choices[0]!=choices[1],axis=1))
    return dict(swap=swap.astype(np.int8),forecast=forecast,first=responses,later=later,
                edit=edits,changes=np.stack(changes),dose=np.array(dose),
                energy=np.array([energy(v) for v in (full,unit,omit,matched,early)]))


def report(src):
    r = Report(len(src["first"]),2031000)
    print("\nEXPLORATORY OPPOSITE HARD TEACHERS WITHIN GATE PATTERNS",digest(src))
    n = (src["swap"]>0).sum(1)
    print("pairs min, median, max, no pairs",n.min(),np.median(n),n.max(),(n==0).sum())
    r.line("fraction N per teacher",n/1024)
    delta = src["first"][:,0]-src["first"][:,1]
    true = delta[:,0]
    r.line("actual +1",true)
    r.line("actual +4",src["later"][:,0]-src["later"][:,1])
    r.line("negative +1, ties half",sign(true,-1))
    for i,name in enumerate(FORECAST):
        q = src["forecast"][:,i]
        r.line(name+" predicted +1",q)
        r.line(name+" MSE / zero",(q-true)**2,true**2)
        r.line(name+" sign",sign(q,true))
    for i,name in enumerate(ARMS[1:]):
        value = delta[:,i+1]
        r.line(name+" observed +1",value)
        r.line(name+" response power / ordinary",value**2,true**2)
        r.line(name+" MSE / zero",(value-true)**2,true**2)
        r.ordered(name+" ordered F1 relative to ordinary",src["edit"][:,i])
    for k,name in enumerate(("A gradient", "B gradient", "B-A gradient", "A step", "B step")):
        r.line(name+" energy + / -",src["dose"][:,0,k],src["dose"][:,1,k])
    for k,name in enumerate(("unit","omit","omitNorm","early")):
        r.line(name+" differential pulse energy / full",src["energy"][:,k+1],src["energy"][:,0])
    print("no nonzero complement for nonzero pulse",np.sum((src["energy"][:,2]==0)&(src["energy"][:,0]>0)))
    for k,t in enumerate((1,4)):
        for l,name in enumerate("AB"):
            r.line(name+f" disagreements +{t}",src["changes"][:,k,l])


if __name__=="__main__":
    mode = sys.argv[1] if len(sys.argv)>1 else "report"
    if mode=="collect":
        rows = [read("balanced",i) for i in range(128)]
        src = {k:np.stack([a[k] for a in rows]) for k in rows[0]}
        if FILE.exists():
            with np.load(FILE) as f:
                assert digest(src)==digest(dict(f))
        else:
            np.savez_compressed(FILE,**src)
        report(src)
    elif mode=="audit":
        with np.load(FILE) as f:
            for k,v in read("balanced",0).items():
                np.testing.assert_array_equal(f[k][0],v)
        print("matched opposite-teacher measurements",0)
    elif mode=="report":
        with np.load(FILE) as f:
            report(dict(f))
    else:
        for i in range(*map(int,sys.argv[1:])):
            write("balanced",i,**test(i))
