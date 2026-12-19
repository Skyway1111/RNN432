"""Stock float32 optimizer check on exactly the same released states and samples."""
import sys

import numpy as np
import torch

from az import zoo
from base import CUT,T,read,seed,log,write
from score import Scores
from start import restore
from verify import targets


def run(i):
    cut,trial,score = (read(k,i) for k in ("cut","trial","score"))
    states = [[restore(i,cut[k].astype(np.float32),CUT) for k in ("A","B","B")] for _ in range(2)]
    stream = torch.Generator().manual_seed(seed(i,2))
    history = [trial["w"][:,:,0]]
    for _ in range(T):
        x = torch.randn(1024,10,generator=stream)
        y = targets(x)
        for u,case in enumerate(states):
            a = case[0][0]
            z = a[1](a[0](x[:,:,None])[1][0])
            g = torch.autograd.grad((z[torch.arange(len(x)),y[1-u]]-z[torch.arange(len(x)),y[u]]).mean(),
                                    list(a.parameters()))
            for j,experiment in enumerate(case):
                if j in (0,u+1):
                    zoo.update(experiment,x,y[u])
                else:
                    net,opt,scheduler = experiment
                    opt.zero_grad(set_to_none=True)
                    out = net[1](net[0](x[:,:,None])[1][0])
                    torch.nn.functional.cross_entropy(out,y[1-u]).backward()
                    for p,add in zip(net.parameters(),g):
                        p.grad.add_(add)
                    opt.step()
                    scheduler.step()
        history.append(np.stack([[zoo.flat(s[0]) for s in case] for case in states]))
    w = np.stack(history,axis=2)
    ref = trial["w"][:,:,:T+1]
    ev = Scores(cut,2039000 if i<0 else 2030000)
    err = abs(ev.L(w)-score["L"])
    changes = np.array([[np.sum(ev.choice(w[u,v,-1])!=ev.choice(ref[u,v,-1])) for v in range(3)] for u in range(2)])
    out = dict(dw=np.max(abs(w-ref),axis=(2,3)), dy=np.max(err,axis=2), changes=changes)
    log("stock fp32",i,out["dw"].max(),out["dy"].max(),changes.sum(),changes.tolist())
    return out


if __name__=="__main__":
    for arg in sys.argv[1:]:
        i=int(arg)
        write("precision",i,**run(i))
