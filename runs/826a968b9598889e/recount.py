"""Independent Torch tally on fresh Gaussian rows and cross-stream reproducibility."""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from base import TIMES,read,write
from score import EVAL
from verify import agreement, net, targets


def paired(p,q,u,v):
    actual = p!=q
    forecast = u!=v
    both = actual & forecast
    return np.array([(both & (p==u) & (q==v)).sum().item(),
                     forecast.sum().item(),actual.sum().item(),both.sum().item()])


@torch.no_grad()
def tally(i):
    pred = read("pred",i)
    score = read("score",i)
    w = read("trial",i)["w"]
    repeat = read("repeat",i)["w"]
    x = torch.from_numpy(np.random.default_rng(2039000 if i<0 else 2030000).standard_normal((EVAL,10)))
    z,n = targets(x)
    logit = lambda v: net(torch.from_numpy(v),x)
    answer = lambda v: logit(v).max(1).indices
    a0 = logit(w[0,0,0])
    impact = logit(w[0,1,0])-a0
    p = a0.softmax(1)
    center = impact-(p*impact).sum(1)[:,None]
    norm = torch.sum(p*center.square())
    errors = []
    again = []
    for u in (0,1):
        fresh = []
        for j,t in enumerate(TIMES):
            q = pred["w"][u,:,t]
            ab = [logit(r) for r in w[u,:,t]]
            a,b,c = [v.max(1).indices for v in ab]
            for v in (0,1):
                r = ab[1+v]-ab[0]
                num = torch.sum(p*center*(r-(p*r).sum(1)[:,None]))
                errors.append(agreement("Y",(num/norm).item(),score["L"][u,v,t]))
                current = score["behavior"][u,v,j+2]
                for l,label in enumerate((z,n)):
                    before = F.cross_entropy(ab[0],label)
                    after = F.cross_entropy(ab[1+v],label)
                    errors.append(agreement("CE",(after-before).item(),current[5+l]))
                    change = ((b,c)[v]==label).sum()-(a==label).sum()
                    errors.append(agreement("accuracy",change.item()/len(a),current[3+l]))
            natural = score["natPairs"][u,j]
            direct = score["dirPairs"][u,j]
            qa,qb,qc = map(answer,q)
            p0,p1 = (answer(q[0]+pred["d"][k,t]) for k in (8,9))
            dz = answer(w[u,1,t]+(q[2]-q[1]))
            sz = answer(w[u,1,t]+(pred["d"][9,t]-pred["d"][8,t]))
            for actual,truth in (
                (paired(a,(b,c)[u],qa,(qb,qc)[u]),natural[0]),
                (paired(a,(b,c)[u],qa,(p0,p1)[u]),natural[3]),
                (paired(b,c,qb,qc),direct[0]),(paired(b,c,p0,p1),direct[2]),
                (paired(b,c,b,dz),direct[4]),(paired(b,c,b,sz),direct[5])):
                np.testing.assert_array_equal(actual,truth)
            ra,rb,rc = [answer(r) for r in repeat[u,:,t]]
            fresh.append([paired(a,(b,c)[u],ra,(rb,rc)[u]),paired(b,c,rb,rc)])
        again.append(fresh)
    return dict(repeated=np.array(again),err=max(errors))


if __name__=="__main__":
    for i in range(*map(int,sys.argv[1:])):
        write("count",i,**tally(i))
