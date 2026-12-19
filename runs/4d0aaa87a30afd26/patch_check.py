"""Independent Torch replay. Push the midpoint defect forward in 160 one-site columns."""
import resource
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri
import torch

from az.model import logits, trace
from patch import ROOT, SAMPLES
from trial import COPIES, HERE, NAMES, NOISE, SIGMAS, load, noisy


def check(w, i, target, eligible):
    x = np.random.default_rng([ROOT,i]).standard_normal((SAMPLES,10))
    ranks = np.argsort(-x,axis=1)[:,:3]
    keep = ranks[:,1]<ranks[:,0]
    p,q,r = ranks[keep].T
    x = x[keep]
    rows = np.arange(len(x))
    top,sec,third = [ndtr(-x[rows,t]) for t in (p,q,r)]
    decay = np.maximum(top/sec,sec/third)
    anchor = x.copy()
    anchor[rows,p] = -ndtri(top/decay**2)
    anchor[rows,q] = -ndtri(sec/decay)
    def winner(a):
        return logits([w],torch.from_numpy(a[None]))[0].argmax(1).numpy()
    j = np.flatnonzero(winner(anchor)==q)
    k = winner(x[j])
    old = (k!=q[j]) & (k<p[j])
    j,k = j[old],k[old]
    assert len(j)==eligible
    x,p,q,r = x[j],p[j],q[j],r[j]
    n = np.arange(len(q))
    d = .75*np.minimum(x[n,p]-x[n,q],x[n,q]-x[n,r])
    batch = np.stack([x]*3)
    batch[:,n,q] += np.array([-1.,0.,1.])[:,None]*d
    y,z,_ = trace(w,torch.from_numpy(batch.reshape(-1,10)))
    y = y.reshape(3,-1,10)
    m = y[:,n,q]-y[:,n,k]
    idx = torch.where((m[0]>0)&(m[1]<0)&(m[2]>0))[0]
    assert len(idx)==target[0]
    if not len(idx):
        return
    p,q,k = [torch.from_numpy(a)[idx] for a in (p,q,k)]
    center = torch.from_numpy(x)[idx]
    low,mid,high = z.reshape(3,-1,10,16)[:,idx]
    avg = (low+high)/2
    u = (low.relu()+high.relu())/2-avg.relu()
    g = torch.where(avg==mid,(avg>0).double(),(avg.relu()-mid.relu())/(avg-mid))
    wi,wh,wo = map(torch.from_numpy,w)
    b = len(idx)
    c = torch.zeros((b,16,160),dtype=wi.dtype)
    for t in range(10):
        c = (wh @ c)*g[:,t,:,None]
        c[:,:,16*t:16*(t+1)] += torch.diag_embed(u[:,t])
    coeff = torch.einsum("bi,bij->bj",wo[q]-wo[k],c)
    peak = coeff.argmax(1)
    row = torch.arange(b)
    dose = u.reshape(b,160)[row,peak]
    large = u.reshape(b,160).argmax(1)
    h = torch.zeros((19,b,16),dtype=wi.dtype)
    eye = torch.eye(16,dtype=wi.dtype)
    for t in range(10):
        h = torch.relu(h @ wh.T + center[:,t,None]*wi)
        h[:16] += eye[:,None,:]*(dose*(peak//16==t))[None,:,None]
        h[16] += u[:,t]*(p==t)[:,None]
        h[17] += u[:,t]*(p!=t)[:,None]
        h[18,row,large%16] += u[row,t,large%16]*(large//16==t)
    correct = ((h @ wo.T).argmax(2)==q).double()
    chosen = correct[peak%16,row].sum()
    counts = [correct[16].sum(),correct[17].sum(),chosen,correct[18].sum(),
              (correct[:16].sum()-chosen)/15]
    np.testing.assert_allclose(counts,target[[10,11,12,13,15]],rtol=0,atol=1e-10)


def main():
    t = time.perf_counter()
    total = 0
    for b,name in enumerate(NAMES):
        with np.load(HERE/("patch_"+name+".npz")) as z:
            stats, counts = z["stats"], z["counts"]
        for s,sigma in enumerate(SIGMAS):
            for j,w in enumerate(noisy(load(name),sigma,COPIES,NOISE+b)):
                check(w,b*COPIES+j,stats[j,s,0],counts[j,s])
                total += int(stats[j,s,0,0])
                if "--check" in sys.argv:
                    print("Patch replay preflight passed",total,"cases CPU_s",time.process_time())
                    return
        print("Patch replay",name,"verified",2*COPIES,"models CPU_s",time.process_time(),flush=True)
    print("PASS Torch forward decomposition for all",total,"selected old-pair losses. "
          "Eligibility, dual rescue, full restorations on onlyP, omitP, peak, largest and raw-norm shams.")
    print("Patch verification CPU_s wall_s peak_KiB",time.process_time(),time.perf_counter()-t,
          resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    main()
