"""Explore the worst precision discrepancies by copying backward signs only."""
import sys

import numpy as np
import torch

from az import zoo
from base import CUT,T,log,read,seed
from flow import Point,labels
from score import Scores
from start import restore
from verify import targets


def trace(i,repair):
    cut,ref = read("cut",i),read("trial",i)["w"]
    states = [[restore(i,cut[k].astype(np.float32),CUT) for k in ("A","B","B")] for _ in range(2)]
    stream = torch.Generator().manual_seed(seed(i,2))
    history = [ref[:,:,0]]
    events = []
    for t in range(T):
        x=torch.randn(1024,10,generator=stream)
        y=targets(x)
        data=x.double().numpy()
        target=labels(data)
        for u,row in enumerate(states):
            for j,(net,opt,scheduler) in enumerate(row):
                v=u if j==0 else j-1
                opt.zero_grad(set_to_none=True)
                hs,final=net[0](x[...,None])
                z=net[1](final[0])
                if j==0:
                    term=(z[torch.arange(len(x)),y[1-u]]-z[torch.arange(len(x)),y[u]]).mean()
                    base=list(torch.autograd.grad(term,list(net.parameters()),retain_graph=True))
                    shared=np.zeros(432)
                torch.nn.functional.cross_entropy(z,y[v]).backward()
                if j>0 and v!=u:
                    for p,add in zip(net.parameters(),base):
                        p.grad.add_(add)
                current=(hs.detach().numpy()>0).transpose(1,0,2)
                wanted=Point(ref[u,j,t],data).open
                correction=np.zeros(432)
                if np.any(current!=wanted):
                    sel=np.argwhere(current!=wanted)[0]
                    events.append((t+1,u,j,int(np.sum(current!=wanted)),*map(int,sel)))
                    b=Point(zoo.flat(net),data)
                    b.h[1:]=hs.detach().double().numpy().transpose(1,0,2)
                    adj=z.detach().softmax(1).double().numpy()-target[v]
                    correction=b.back(adj,wanted)-b.back(adj,current)
                    if j==0:
                        a=target[1-u]-target[u]
                        shared=b.back(a,wanted)-b.back(a,current)
                if j>0 and v!=u:
                    correction+=shared
                if repair and np.any(correction):
                    for p,block in zip(net.parameters(),torch.from_numpy(correction).float().split((16,256,160))):
                        p.grad.add_(block.view_as(p))
                opt.step()
                scheduler.step()
        history.append(np.stack([[zoo.flat(s[0]) for s in group] for group in states]))
    w=np.stack(history,axis=2)
    ev=Scores(cut,2030000)
    score=read("score",i)
    change=np.array([[np.sum(ev.choice(w[u,j,-1])!=ev.choice(ref[u,j,T])) for j in range(3)] for u in (0,1)])
    dw=np.amax(abs(w-ref[:,:,:T+1]),axis=(2,3))
    dy=np.amax(abs(ev.L(w)-score["L"]),axis=2)
    if not repair:
        saved=read("precision",i)
        for k,a in (("dw",dw),("dy",dy),("changes",change)):
            np.testing.assert_array_equal(a,saved[k])
    log("precision trace",i,"repair",repair,"events",len(events),"first",events[:3],
        "max W",dw.max(),"max L",dy.max(),"answers",change.tolist())


if __name__=="__main__":
    for value in sys.argv[1:]:
        for flag in (False,True):
            trace(int(value),flag)
