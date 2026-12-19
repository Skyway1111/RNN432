"""Post hoc diagnosis of the held ARC n=4 miss. No selection or estimator changes."""
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from time import process_time
import sys

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import spearmanr
from layout import SEEDS, discrepancy
from refine import LAYOUT, SETUP, LINE, balance, grid, sweep
from study import ALT, ROOT, LEVEL, NAMES, NREF, COPIES, digest, read, panel, load, noisy

OTHER = (1,2,8)
FACTORS = "FDZYLP"
PICKED = SEEDS.index(LAYOUT)


def ranks(seed):
    x,idx,w,sp,_,hi = grid(4,seed)
    u = ndtr(x)/ndtr(hi)
    i,j,k = idx.T
    slot = np.argsort(-u,1)
    slot = slot[(slot!=i[:,None])&(slot!=j[:,None])&(slot!=k[:,None])].reshape(-1,7)
    a = np.take_along_axis(u,slot,1)
    return (idx,a[:,0],sp[:,1],sp[:,0]/(1-sp[:,1]),a[:,1]/a[:,0],
            a[:,2:]/a[:,1,None],slot,w,hi)


def swap(key,seed):
    base = list(ranks(LAYOUT))
    alt = ranks(seed)
    np.testing.assert_equal(base[0],alt[0])
    r = 1+FACTORS.index(key)
    base[r] = alt[r]
    if key=="D":
        base[-2] = alt[-2]
    idx,f,d,z,y,low,slot,w,hi = base
    v = z*(1-d)
    sp = np.column_stack((v,d,1-v-d))
    p = np.empty((len(idx),10))
    row = np.arange(len(p))[:,None]
    p[row,idx] = np.column_stack((f+(1-f)*(v+d),f+(1-f)*v,f))
    p[row,slot] = f[:,None]*np.column_stack((np.ones(len(p)),y,y[:,None]*low))
    return ndtri(p*ndtr(hi)),idx,w,sp,balance(idx,w,sp,4),hi


def stack(rules):
    arrays = list(zip(*rules))
    x,idx,w,sp,f = [np.stack(v) for v in arrays[:5]]
    assert len(set(arrays[5]))==1
    return x.reshape(-1,10),idx.reshape(-1,3),sp,f,arrays[5][0]


@cache
def joint(n):
    if n==0:
        return stack([swap(k,s) for k in FACTORS for s in ALT])
    return stack([grid(n,s) for s in SEEDS])


def evaluate(w,n,attribute=False):
    x,idx,sp,f,hi = joint(n)
    ret = sweep(w,x,idx,hi).reshape(len(f),-1,8)
    count = ret[:,:,3].sum(1)+SETUP+LINE*f.shape[1]
    assert count.max() <= LEVEL*(n or 4)
    p = (f*ret[:,:,:3]).sum((1,2))
    if not attribute:
        return p
    pos = idx.reshape(len(f),-1,3)[PICKED]
    key = 3*(pos[:,2,None]-2)+np.arange(3)
    weight = f[PICKED]*(sp[PICKED]-ret[PICKED,:,:3])
    miss = np.bincount(key.ravel(),weights=weight.ravel(),minlength=24)
    assert abs(1-miss.sum()-p[PICKED]) < 1.e-12
    return p,miss


def run(trial):
    for n in (0,1,2,4,8):
        joint(n)
    x,idx,w,sp,c,hi = grid(4)
    for k in FACTORS:
        a = swap(k,LAYOUT)
        np.testing.assert_allclose(a[0],x,atol=2e-11)
        np.testing.assert_allclose(a[4],c,atol=1e-15)
    if trial:
        w = noisy(load("example"),.002,1,2155850)[0]
        print("Trial arrays",evaluate(w,4,True)[0].shape,evaluate(w,0).shape)
        return
    cases = [w for g in range(2) for b in range(6) for w in panel(g,b)]
    arc = [cases[i] for i in np.arange(len(cases)).reshape(2,6,-1)[:,0].ravel()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        preds = np.array(list(pool.map(lambda w:evaluate(w,4),cases)))
        print("n4 CPU",process_time(),flush=True)
        extra = np.array(list(pool.map(lambda w:[evaluate(w,n) for n in OTHER],arc)))
        swapped = np.array(list(pool.map(lambda w:evaluate(w,0),arc))).reshape(len(arc),6,len(ALT))
        attr = np.array([evaluate(w,4,True)[1] for w in arc])
    data = dict(preds=preds,extra=extra,swapped=swapped,miss=attr)
    np.savez_compressed(ROOT/"forensics.npz",**data)
    print("Forensics digest",digest(data))


def report():
    from score import totals,fmt
    p,o,diag = [read(ROOT/f"{k}.npz") for k in ("forecast","observed","forensics")]
    y,v,_,_ = totals(o["hist"][:-6])
    pr = diag["preds"]
    np.testing.assert_allclose(pr[:,PICKED],p["forecast"][:-6,2,0,0],rtol=0,atol=1e-13)
    geom = np.array([discrepancy(4,s) for s in SEEDS])
    geom = (geom/(geom.mean(0)+1e-15)).mean((1,2))
    print("POST HOC n4 layout audit after seeing ARC .002. Lower rank is better, no reselection. Seed",LAYOUT)
    print("Full iid ratios. Selected, rank of 64, p05 p50 p95, count >1; n4 Spearman with analytic n4 discrepancy.")
    for g in range(2):
        sl = slice(g*6*COPIES,(g+1)*6*COPIES)
        arc = slice(sl.start,sl.start+COPIES)
        probe = slice(g*COPIES,(g+1)*COPIES)
        for name,ids in (("pool",sl),("example",arc)):
            for n in ((4,) if name=="pool" else (1,2,4,8)):
                a = pr[ids] if n==4 else diag["extra"][probe,OTHER.index(n)]
                e = a-y[ids,None]
                loss = ((e**2).mean(0)-v[ids].mean()/NREF)*(LEVEL*n//2880)/v[ids].mean()
                print(g,name,n,round(loss[PICKED],4),1+int((loss<loss[PICKED]).sum()),
                      fmt(np.quantile(loss,[.05,.5,.95])),(loss>1).sum(),
                      round(spearmanr(geom,loss).statistic,4) if n==4 else "-")
        err = pr[arc,PICKED]-y[arc]
        miss = np.subtract(*o["hist"][arc].sum(1).transpose(1,0,2))/NREF
        d = miss-diag["miss"][probe]
        np.testing.assert_allclose(d.sum(1),err,atol=1e-12)
        terms = (d*err[:,None]-miss*y[arc,None]/(NREF-1)).mean(0)
        np.testing.assert_allclose(terms.sum(),(err**2-v[arc]/NREF).mean())
        print("ARC n4 bias",round(err.mean(),6),"additive signed bias ×1000 and corrected MSE shares, arriving rank 3 2 1")
        for k in range(8):
            j = slice(3*k,3*k+3)
            print(k+3,fmt(d[:,j].mean(0)*1e3),fmt(terms[j]/terms.sum()))
        print("Change one group of assignments, ARC n4. MSE ratios mean/median/range over eight assignments, mean bias ×1000")
        for h,key in enumerate(FACTORS):
            e = diag["swapped"][probe,h]-y[arc,None]
            loss = ((e**2).mean(0)-v[arc].mean()/NREF)*(4*LEVEL//2880)/v[arc].mean()
            print(key,fmt([loss.mean(),np.median(loss),loss.min(),loss.max(),e.mean()*1000]))


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        run(sys.argv[1]=="trial")
    print("CPU",process_time())
