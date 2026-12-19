"""Recompute the post-score finite Adam contrast from the stored ordinary gradients."""
import sys
import numpy as np
import torch

from audit import TorchState
from base import normal, read, seed
from verify import forward


def check(i,log):
    w = read("start",i)["state"]
    h = torch.tensor(read("prior",i)["H"])
    p = read("matched2_",i)
    plus,minus = TorchState(w),TorchState(w)
    for g,f in zip(p["g"],p["f"]):
        d = (plus.w.detach()-minus.w.detach())/2
        plus.apply(torch.tensor(g-f)+h@d)
        minus.apply(torch.tensor(g+f)-h@d)
    shift = (plus.w.detach()-minus.w.detach())/2
    z = torch.tensor(p["w"][-1,0])
    a,b = map(torch.tensor,read("trial2_",i)["states"][-1,0,:,0])
    x = torch.tensor(normal(seed(i,5),16384))
    v,u = forward(a,x),forward(b,x)
    y = x.argsort(dim=1,stable=True)[:,-2]
    j,k = forward(z+shift,x),forward(z-shift,x)
    truth = (v-u)/2
    pred = (j-k)/2
    truth -= truth.mean(1,keepdims=True)
    pred -= pred.mean(1,keepdims=True)
    summary = [((truth-pred)**2).sum(),(truth**2).sum(),(pred**2).sum(),(truth*pred).sum()]
    c,d,e,f = [t.argmax(1) for t in (v,u,j,k)]
    exact = (c==e)&(d==f)
    actual = c!=d
    guess = e!=f
    wrong = actual&(c!=y)&(d!=y)
    wg = guess&(e!=y)&(f!=y)
    summary.extend([2*(actual&exact).sum(),2*(wrong&exact).sum(),actual.sum()+guess.sum(),wrong.sum()+wg.sum()])
    values = np.array([q.item()/len(x) for q in summary])
    saved = np.array([float(t) for t in log[i].split()[2:]])
    np.testing.assert_allclose(values,saved[:8],rtol=1e-10,atol=1e-11)
    assert abs(shift[int(saved[8])].item()-saved[10])<1e-10
    print("finite AdamW",i,"summary maximum discrepancy",abs(values-saved[:8]).max())


if __name__=="__main__":
    path = sys.argv[1]
    log = [s for s in open(path) if s.startswith("saturation ")]
    assert len(log)==112
    for i in (0,57,76,111):
        check(i,log)
