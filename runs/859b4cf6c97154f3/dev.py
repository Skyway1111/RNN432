"""Exploratory pilots only. Cache is never used for held observations."""
from concurrent.futures import ThreadPoolExecutor
import sys
from time import process_time

import numpy as np
import torch

from model import CACHE, RNG, prefix, advance, batches, candidates, gate

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
MODES=range(18)
TAPS=[1,16,64,256,1024]


def pilot(i):
    # Distinct roots for weights, training and each evaluation panel.
    s=prefix(2360100+i,2360200+i)
    x=RNG(2360300+i).normal(size=(2048,10))
    j=candidates(s[0],x).argmin()
    x=RNG(2360400+i).normal(size=(2048,10))
    y=gate(s[0],x,j)
    q=batches(RNG(2360500+i),1024)
    out=[]
    rows=[]
    for k in MODES:
        z=s.copy()
        stats=[]
        last=0
        line=[]
        for t in TAPS:
            r=advance(z,8192+last,q[last:t],k,j,details=True)
            line.append(gate(z[0],x,j))
            a=r[:,432:].reshape(-1,8,16)
            norm=np.linalg.norm(a,axis=-1)
            unit=a / np.maximum(norm[...,None],1e-20)
            stats.append(np.r_[norm.mean(0), np.mean(unit[:,:2]*unit[:,4:5],0).sum(-1), z[0,j]])
            last=t
        out.append(line)
        rows.append(stats)
    np.savez(CACHE/f"dev{i}.npz",s=s,j=j,y=y,out=out,rows=rows)
    return i


def report(n):
    files=[np.load(CACHE/f"dev{i}.npz") for i in range(n)]
    s,j,y,z,r=[np.stack([f[k] for f in files]) for k in ("s","j","y","out","rows")]
    print("cut", np.column_stack([j,y[:,1:]]).round(3))
    for a,t in enumerate(TAPS):
        v=z[:,:,a]
        print("t",t,"mode qabs-vs-N, q-vs-j, excess, abs, RMSE, acc, CE, veto, beta, a, sign+, start u d norm, edit, cosine")
        for k in MODES:
            print(k, np.r_[(v[:,0,0]!=v[:,k,0]).mean(), (v[:,k,0]!=j).mean(),v[:,k,1:].mean(0), (v[:,k,8]>0).mean(),r[:,k,a,[0,1,7,8,9]].mean(0)].round(4))
    for k in [0,1,2,3,4,10,11]:
        print("mode",k,"excess",z[:,k,:,1].round(4),"final a",z[:,k,-1,8].round(4))
    print("64 U-D",(z[:,1,2,1]-z[:,2,2,1]).round(4))


if __name__=="__main__":
    n=int(sys.argv[1])
    timer=process_time()
    if len(sys.argv)>2:
        with ThreadPoolExecutor(2) as pool:
            for i in pool.map(pilot,range(int(sys.argv[2]),n)):
                print(i,"cpu",process_time()-timer)
    report(n)
