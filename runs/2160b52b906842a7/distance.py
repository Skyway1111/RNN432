"""Distance to any old-additive or prefix-fixed classifier, including errors."""
from itertools import permutations
import sys

import numpy as np
from scipy.special import ndtri

from bound import bounds
from cases import CUTS, TEST, base, ci, models, rng
from run import cost


def feedback(edge):
    """Fewest violated directed edges in any total order. Skip DAGs."""
    graph = edge > 0
    _, k, _ = graph.shape
    for _ in range(k):
        graph &= graph.any(1)[:, :, None]
    cycles = graph.any((1,2))
    out = np.zeros(len(edge), int)
    if not cycles.any():
        return out
    e = edge[cycles]
    best = np.zeros((1 << k,len(e)), int)
    for mask in range(1, 1 << k):
        ids = [i for i in range(k) if (mask >> i) & 1]
        # Place j first. Charge each incoming edge from another remaining node.
        best[mask] = np.minimum.reduce([best[mask ^ (1<<j)] + e[:,ids,j].sum(1) for j in ids])
    out[cycles] = best[-1]
    return out


def distance(y, k):
    y = np.minimum(y, k)
    b, _, r = y.shape
    i, j = y[:,0], y[:,1]
    valid = (i < k) & (j < k) & (i != j)
    addr = k*k*np.arange(b)[:,None] + k*i + j
    edge = np.bincount(addr[valid], minlength=b*k*k).reshape(b,k,k)
    both = np.minimum(edge, edge.transpose(0,2,1))
    conflict = both.sum((1,2)) // 2
    extra = feedback(edge-both)
    addr = y.reshape(-1,r) + (k+1)*np.arange(2*b)[:,None]
    count = np.bincount(addr.ravel(), minlength=2*b*(k+1)).reshape(2*b,k+1)[:,:k]
    fixed = (count.sum(1) - count.max(1)).reshape(-1,2).sum(1)
    out = np.stack((fixed,conflict,conflict+extra),1) / (2*r)
    assert (out[:,2] <= .25).all() and (out[:,2] <= out[:,0]).all()
    return out


def test():
    edge = rng(470999).integers(0,6,(30,5,5))
    idx = np.arange(5)
    edge[:,idx,idx] = 0
    brute = np.minimum.reduce([np.tril(edge[:,p][:,:,p], -1).sum((1,2))
                               for p in permutations(range(5))])
    assert np.array_equal(feedback(edge), brute)
    # Three incompatible choices in a directed cycle. No two-cycle is required.
    z = np.array([[[0,1,2], [1,2,0]]])
    np.testing.assert_allclose(distance(z,3), [[2/3,0,1/6]])


def evaluate(n,k,size,seed,r=64):
    random = rng(seed)
    ms = dict(models(n))
    results = {label:[] for label in ("truth", *ms)}
    print(f"\nDistance n={n} k={k} Latin R={r} seed={seed} prefixes={size}",
          f"task D/2={float(bounds(n,k)[0]/2):.8f}", flush=True)
    for start in range(0,size,512):
        b = min(size-start,512)
        idx = np.arange(b)
        x = random.standard_normal((b,k))
        a,t = x.argsort()[:,-2:][:,::-1].T
        m,s = x[idx,a], x[idx,t]
        x = np.stack([x,x],1)
        x[idx,1,a], x[idx,1,t] = s,m
        order = random.random((b,r,n-k)).argsort(1)
        suffix = ndtri((order + random.random(order.shape)) / r)
        h = (suffix > m[:,None,None]).sum(2) == 1
        l = suffix.max(2) < s[:,None]
        truth = np.where(h[:,None],np.stack([a,t],1)[:,:,None],
                         np.where(l[:,None],np.stack([t,a],1)[:,:,None], k))
        results["truth"].append(distance(truth,k))
        for label, model in ms.items():
            state = model.forward(x)[:,:,None,:]
            for token in suffix.transpose(2,0,1):
                state = np.maximum(state @ model.wh.T + token[:,None,:,None]*model.wi, 0)
            y = (state @ model.wo.T).argmax(-1)
            if not start:
                xx = np.concatenate([np.broadcast_to(x[:5,:,None],(5,2,r,k)),
                                     np.broadcast_to(suffix[:5,None],(5,2,r,n-k))],3)
                assert np.array_equal(y[:5], (model.forward(xx) @ model.wo.T).argmax(-1))
            results[label].append(distance(y,k))
    delta = np.sqrt(np.log(34/.05)/(2*size))
    for label, batches in results.items():
        fixed, simple, dp = np.concatenate(batches).T
        print(label, "fixed", ci(fixed), "additive", ci(dp), "longer cycle gain",
              f"{np.mean(dp-simple):.8g}", "simultaneous lower fixed/add",
              "-" if label == "truth" else
              f"{fixed.mean()-(1-1/k)*delta:.6f} {dp.mean()-.25*delta:.6f}")
    cost("distance")


if __name__ == "__main__":
    test()
    smoke = "--smoke" in sys.argv
    for n,k in CUTS:
        evaluate(n,k,512 if smoke else TEST,470999 if smoke else base(n,k)+60000)
