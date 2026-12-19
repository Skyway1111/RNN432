"""Project away the information in gradient and update lengths, using the same label pairs."""
import sys

import numpy as np

from balanced import batch
from base import CUT, ROOT, digest, read, sobol, write
from flow import Point, inverse, step
from report import Report, sign
from score import Scores, counts, logits

FILE = ROOT/"orthogonal.npz"
ARMS = ("full", "parallel", "perp", "four", "fourNorm")


def direction(a,b,current):
    x = sobol(2036800,11)
    z = logits(a,x)
    y = logits(b,x)-z
    p = Point(a,x).p
    adj = p*(y-(p*y).sum(1,keepdims=True))
    return Point(current,x).back(adj)/(adj*y).sum()*len(x)


def experiment(i,random,verify=False):
    cut = read("cut",i)
    A,B = cut["A"],cut["B"]
    s = read("randomized" if random else "balanced",i)["swap"][:,None]
    x,y = next(batch(i,random))
    mid = y[0]+.5*abs(s)*(y[1]-y[0])
    shift = .5*s*(y[0]-y[1])
    a,b = Point(A[0],x),Point(B[0],x)
    ga,gb = a.back(a.p-mid),b.back(b.p-mid)
    p = inverse(B[2],CUT)
    k = b.back(shift)-a.back(shift)
    g = gb-ga
    ra = step(A,ga,0,p)[0]-A[0]
    rb = step(B,gb,0,p)[0]-B[0]
    basis = np.stack([g,gb,rb,rb-ra]).T
    q,r = np.linalg.qr(basis*np.sqrt(p[:,None]))
    assert np.min(abs(np.diag(r)))>1e-12
    def remove(m):
        return k-q[:,:m] @ (q[:,:m].T @ (k*np.sqrt(p)))/np.sqrt(p)
    perp,rest = remove(1),remove(4)
    norm = lambda h:np.linalg.norm(h*np.sqrt(p))
    variants = np.stack([k,k-perp,perp,rest,rest*norm(k)/norm(rest) if norm(rest)>0 else rest])
    ener = np.sum(variants**2*p,axis=1)
    np.testing.assert_allclose(ener[0],ener[-1],rtol=1e-10)
    force = gb+np.array([1,-1])[:,None,None]*variants
    h = read("pred",i)["hyp"]
    middle = step(B,gb,0)[0]
    grad = direction(A[0],B[0],middle)
    ev = Scores(cut,2036600 if random else 2036000)
    if verify:
        check_grad(A,B,middle,grad,force)
    def apply(fixed):
        updates = np.stack([[step(B,v,0,fixed)[0] for v in row] for row in force])
        db = updates-B[0]
        da = step(A,ga,0,fixed)[0]-A[0]
        measures = np.stack([((force-ga)**2*p).sum(-1),(force**2*p).sum(-1),
                             (db**2).sum(-1),((db-da)**2).sum(-1)])
        delta = (measures[:,0]-measures[:,1])/measures.mean(1)
        assert np.max(abs(delta[0,2:]))<1e-11 and np.max(abs(delta[:2,3:]))<1e-11
        if fixed is not None:
            assert np.max(abs(delta[:,3:]))<1e-10
        diff = updates[0]-updates[1]
        pred = np.stack([diff @ h,diff @ grad])
        pair = np.stack([logits(w,ev.x) for w in updates.reshape(-1,432)]).reshape(2,len(ARMS),len(ev.x),10)
        outcome = ((pair[0]-pair[1])*ev.project).sum((1,2))
        choices = pair.argmax(3)
        observed = np.stack([counts(choices[1,0],choices[0,0],choices[1,j],choices[0,j]) for j in range(len(ARMS))])
        return dict(delta=delta,pred=pred,actual=outcome,changed=(choices[0]!=choices[1]).mean(1),pairs=observed)
    live,fixed = apply(None),apply(p)
    return dict(energy=ener,**{k:np.stack([live[k],fixed[k]]) for k in live})


def check_grad(A,B,middle,grad,forces):
    import torch
    from verify import agreement,net
    x = torch.from_numpy(sobol(2036800,11))
    a = net(torch.tensor(A[0]),x)
    y = net(torch.tensor(B[0]),x)-a
    p = a.softmax(1)
    q = p*(y-(y*p).sum(1,keepdims=True))
    m = torch.tensor(middle,requires_grad=True)
    g = torch.autograd.grad((net(m,x)*q).sum()/(q*y).sum(),m)[0]
    e = agreement("one-step readout gradient",g.numpy(),grad)
    v = [torch.tensor(B[0],requires_grad=True) for _ in range(10)]
    opt = torch.optim.AdamW(v,lr=.01*(CUT/16384)*.01**(CUT/524288),weight_decay=.001,foreach=False)
    for w,f in zip(v,forces.reshape(-1,432)):
        opt.state[w] = dict(step=torch.tensor(float(CUT)),exp_avg=torch.tensor(B[1]),exp_avg_sq=torch.tensor(B[2]))
        w.grad = torch.tensor(f)
    opt.step()
    e = max(e,max(agreement("stock pulse",v0.detach().numpy(),step(B,f,0)[0])
                  for v0,f in zip(v,forces.reshape(-1,432))))
    print("independent readout derivative and stock updates",e)


def report(src):
    print("\nEXPLORATORY EQUAL LENGTHS",digest(src))
    r = Report(len(src["energy"]),2031000)
    for j,design in enumerate(("oriented","randomized")):
        print(design)
        e = src["energy"][:,j]
        for k,name in enumerate(ARMS):
            r.line(name+" energy / full",e[:,k],e[:,0])
        for l,mode in enumerate(("live","fixed")):
            print(mode,"max absolute relative imbalance, last two arms across four metrics",
                  np.max(abs(src["delta"][:,j,l,:,3:]),axis=(0,2)))
            truth = src["actual"][:,j,l]
            for k,name in enumerate(ARMS):
                a = truth[:,k]
                tag = mode+" "+name
                r.line(tag+" observed L",a)
                if k:
                    r.line(tag+" power / full",a*a,truth[:,0]**2)
                    r.line(tag+" MSE vs full / zero",(a-truth[:,0])**2,truth[:,0]**2)
                    r.ordered(tag+" ordered F1 vs full",src["pairs"][:,j,l,k])
                r.line(tag+" changed",src["changed"][:,j,l,k])
                for r0,readout in enumerate(("release","midpoint")):
                    q = src["pred"][:,j,l,r0,k]
                    r.line(tag+" "+readout+" MSE / zero",(a-q)**2,a*a)
                    r.line(tag+" "+readout+" sign",sign(a,q))


if __name__=="__main__":
    mode = sys.argv[1] if len(sys.argv)>1 else "report"
    if mode=="report":
        with np.load(FILE) as f:
            report(dict(f))
    elif mode=="collect":
        rows = [read("orthogonal",i) for i in range(128)]
        data = {k:np.stack([a[k] for a in rows]) for k in rows[0]}
        if FILE.exists():
            with np.load(FILE) as f:
                assert digest(data)==digest(dict(f))
        else:
            np.savez_compressed(FILE,**data)
        report(data)
    elif mode=="audit":
        with np.load(FILE) as f:
            for k,v in read("orthogonal",0).items():
                np.testing.assert_array_equal(f[k][0],v)
        print("matched equal-length arms",0)
    else:
        for i in range(*map(int,sys.argv[1:])):
            out = [experiment(i,b,i in (0,8,27,41,96)) for b in (False,True)]
            write("orthogonal",i,**{k:np.stack([v[k] for v in out]) for k in out[0]})
