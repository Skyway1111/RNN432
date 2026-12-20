"""Independent K=1 assay. Factor the input law; edit one readout row or an upper rank."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtri

from common import ROOT, archive, persist

B = 8192
POSITIONS = ["fifth","fourth","sixth","adjacent","similar"]
DOSE = [.01,.05,.25]
ARMS = ["raw","near2","far2","near3","far3"]
COLS = ["hit","delta","v5","gross","sh5","unique","uniqueC"]
CUTOFF = ["veto","sh","matched","a01","a05","a25"]


def draw(seed):
    g = np.random.default_rng(seed)
    f = g.beta(7,4,B)
    u = np.empty((B,10))
    u[:,:3] = 1-np.sort(g.random((B,3)),1)*(1-f[:,None])
    u[:,3] = f
    r = g.random(B)
    u[:,4] = f*(5+r)/6
    u[:,5:] = np.sort(g.random((B,5)),1)[:,::-1]*(5*f[:,None]/6)
    lo,hi = ndtri(5*f/6),ndtri(f)
    mu = np.sqrt(18/np.pi)*(np.exp(-lo*lo/2)-np.exp(-hi*hi/2))/f
    perm = g.random((B,10)).argsort(1)
    k = np.arange(B)
    z = np.empty_like(u)
    z[k[:,None],perm] = ndtri(u)
    y = z.copy()
    y[k,perm[:,4]] = mu
    np.testing.assert_array_equal(np.argsort(-y,axis=1),perm)
    pairs = [(z,y)]
    low = []
    for j in (1,2):
        w = u[:,j-1]-u[:,j+1]
        small = u[:,j] < u[:,j+1]+.5*w
        alt = ndtri(u[:,j] + np.where(small,.5*w,-.5*w))
        variants = [v.copy() for v in (z,y)]
        for v in variants:
            v[k,perm[:,j]] = alt
            np.testing.assert_array_equal(np.argsort(-v,axis=1),perm)
        pairs.append(variants)
        low.append(small)
    return pairs, low, perm, r


def evaluate(w, x):
    h = np.zeros((len(x),16))
    for v in x.T:
        h = np.maximum(0,h @ w[16:272].reshape(16,16).T + v[:,None]*w[:16])
    return h @ w[272:].reshape(10,16).T, h


def compare(w, pair, rank, full, check):
    a, ha = evaluate(w,pair[0])
    b, hb = evaluate(w,pair[1])
    i = np.arange(len(a))
    y, f = rank[:,1],rank[:,4]
    ra, rb = a.argmax(1),b.argmax(1)
    c0, c1 = (ra==y).astype(int), (rb==y).astype(int)
    delta = c1-c0
    push = (b[i,y]-b[i,f])-(a[i,y]-a[i,f])
    out = w[272:].reshape(10,16)
    unit = np.sqrt(np.mean(np.sum((out-out.mean(0))**2,1)))/4
    ta,tb = ha.sum(1)*unit, hb.sum(1)*unit
    slot = [f]
    if full:
        time = abs(np.arange(10)-f[:,None])
        score = abs(b-b[i,f,None])
        for j in (y,f):
            time[i,j],score[i,j] = 20,np.inf
        slot += [rank[:,3],rank[:,5],time.argmin(1),score.argmin(1)]
    metrics = []
    for pos in slot:
        # Literal veto prior to argmax, followed by partial penalties in output-weight units.
        aa, bb = a.copy(), b.copy()
        aa[i,pos], bb[i,pos] = -np.inf,-np.inf
        no_a = (aa.argmax(1)==y).astype(int)
        no_b = (bb.argmax(1)==y).astype(int)
        ma, mb = a[i,y]-a[i,pos], b[i,y]-b[i,pos]
        def win(m):
            return (m>0)|((m==0)&(y<pos))
        v = delta - (no_b-no_a)
        s = .5*(delta + no_a*win(mb)-no_b*win(ma))
        if pos is f:
            data = np.column_stack((c0,delta,v,abs(delta),s,no_a-c0,no_b-c1))
        if not full:
            break
        matched = .5*(delta + no_a*win(ma+push)-no_b*win(mb-push))
        if pos is f:
            np.testing.assert_array_equal(s,matched)
        doses = []
        for alpha in DOSE:
            pa = no_a*win(ma+ta*alpha)
            pb = no_b*win(mb+tb*alpha)
            if check:
                for p in range(10):
                    sel = pos == p
                    edit = out.copy()
                    edit[p] -= alpha*unit
                    np.testing.assert_array_equal((ha[sel] @ edit.T).argmax(1)==y[sel],pa[sel])
                    np.testing.assert_array_equal((hb[sel] @ edit.T).argmax(1)==y[sel],pb[sel])
            doses.append(delta-(pb-pa))
        metrics.append(np.column_stack([v,s,matched,*doses]).sum(0))
    return data,np.array(metrics)


def run(w, seed, check=False):
    pairs, low, perm, r = draw(seed)
    original, scores = compare(w,pairs[0],perm,True,check)
    paired = [original.sum(0)]
    for x,s in zip(pairs[1:],low):
        change, _ = compare(w,x,perm,False,False)
        paired.extend([original[s].sum(0)+change[~s].sum(0),original[~s].sum(0)+change[s].sum(0)])
        np.testing.assert_array_equal(paired[-2]+paired[-1],paired[0]+change.sum(0))
    q = (10*r).astype(int)
    frequency = np.array([np.r_[np.sum(q==j),original[q==j].sum(0)] for j in range(10)])
    return np.array(paired),scores,frequency


def acquire(lo, hi, blocks):
    w0 = archive()
    t = process_time()
    summaries = []
    for i in range(lo,hi):
        noise = np.random.Generator(np.random.PCG64([5431000,i])).standard_normal(432)
        results = []
        for scale in (.002,.004):
            data = [run(w0[i]+noise*scale,[5434200,i,b]) for b in range(blocks)]
            results.append([np.sum(a,0) for a in zip(*data)])
        summaries.append(results)
        if (i+1)%8==0:
            print(i+1,"independent CPU",round(process_time()-t,3))
    paired,scores,bins = [np.stack([np.stack([s[j] for s in m]) for m in summaries]) for j in range(3)]
    persist(f"challenge{lo}",paired=paired,scores=scores,bins=bins,n=blocks*B,starts=np.arange(lo,hi),
            arms=np.array(ARMS),cols=np.array(COLS),slots=np.array(POSITIONS),metrics=np.array(CUTOFF))


def report():
    from report import bands, ratio
    data = []
    for lo in range(0,192,48):
        with np.load(ROOT/f"challenge{lo}.npz") as z:
            np.testing.assert_array_equal(z["starts"],np.arange(lo,lo+48))
            n = z["n"]
            data.append((z["paired"],z["scores"],z["bins"]))
    p,s,b = [np.concatenate(x) for x in zip(*data)]
    print("\nExploratory independent K=1 direct NumPy; N",n,"per learner, 192 learners; rates x1000")
    print(ARMS,COLS)
    print(p.mean(0)/n*1000)
    print(POSITIONS,CUTOFF)
    print(s.mean(0)/n*1000)
    print("Raw residual decile, n, rate x1000",COLS)
    totals = b.sum(0)
    print(np.concatenate([totals[:,:,:1],totals[:,:,1:]/totals[:,:,:1]*1000],-1))
    r = p[:,:,:,2]/n*1000
    h = s[:,:,:,5]/n*1000
    tests = {"near2 - 1.2 far2":r[:,:,1]-1.2*r[:,:,2],"alpha.25 -.50 V5":h[:,:,0]-.5*r[:,:,0]}
    for j,name in enumerate(POSITIONS[1:],1):
        tests["alpha.25 fifth - "+name] = h[:,:,0]-h[:,:,j]
    bands(tests,5438010,"exploratory thresholds")
    for k in (1,3):
        print(ARMS[k],"V5 near/far pointwise",ratio(r[:,:,k],r[:,:,k+1]))
    print("V5 incidence pointwise fraction of signed delta",ratio(r[:,:,0],p[:,:,0,1]/n*1000))


if __name__=="__main__":
    if sys.argv[1] == "pilot":
        with np.load(ROOT.parents[1]/"data"/"terminals.npz") as z:
            w = z["W"][0].astype(float)
        run(w,5439030,True)
        t = process_time()
        for i in range(4):
            run(w,[5439031,i])
        print("all physical readout checks OK; CPU for 32768",process_time()-t)
    elif sys.argv[1] == "report":
        report()
    else:
        acquire(*map(int,sys.argv[1:]))
