"""Paired, reference-noise corrected assessment. The estimator never imports this module."""
from time import process_time
import csv

import numpy as np

from study import (ROOT, CAPS, K, COPIES, EXTRA, FULL, IID, SIGMA, NAMES, LEVELS,
                   METHODS, DIAG, COND, ALT, NREF, NCLEAN, role, read, digest, CODES)

REPS = 20_000
BOOT = 2143000
PAID = np.ones((9,len(METHODS)),bool)
PAID[4:,-1] = False


def fmt(x,d=3):
    return " ".join(f"{v:.{d}f}" for v in x)


def bounds(a,alpha=.05):
    return np.concatenate((a[:1],np.quantile(a[1:],[alpha/2,1-alpha/2],axis=0)))


def show(a,d=3):
    return f"{a[0]:.{d}f}[{a[1]:.{d}f},{a[2]:.{d}f}]"


def bootstrap(rng,x,n):
    # First row is the observed mean. All methods, levels and references travel together.
    weights = np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1/n),REPS)))/n
    return {k:(weights@v.reshape(n,-1)).reshape((len(weights),*v.shape[1:])) for k,v in x.items()}


def totals(hist):
    n,h = hist.sum(axis=-1).transpose(2,0,1)
    half = h/n
    r = h.sum(1)/n.sum(1)
    t = n.sum(1)
    return r,r*(1-r)*t/(t-1),half,t


def panel_data(p,o,g):
    count = 6*COPIES
    sl = slice(g*count,(g+1)*count)
    r,v,half,t = totals(o["hist"][sl])
    assert (t==NREF).all()
    a,c = p["forecast"][sl].transpose(3,0,1,2)
    assert np.all((c>0)==PAID) and np.all(np.isfinite(a)==PAID)
    e = np.where(PAID,a-r[:,None,None],0.)
    f = v[:,None,None]/NREF
    loss = e**2-f
    spent = v[:,None,None]/np.maximum(c//2880,1)
    sparse = o["sparse"][sl,0]
    cheap = v[:,None]/np.maximum(1,(CAPS-272)//sparse[:,None])
    paid_sparse = v[:,None]/np.maximum(1,(c[:,:,0]-272)//sparse[:,None])
    measured = o["draw"][sl]/K-r[:,None,None]
    raw = p["changes"][sl,:3,0]-r[:,None]
    diag = np.column_stack((e[:,-1,1],raw,e[:,-1,0]))
    cross = ((a-half[:,0,None,None])*(a-half[:,1,None,None]))
    delta = (half[:,0]-half[:,1])/np.sqrt(4*v/NREF)
    print("sigma",SIGMA[g],"models",count,"clean separate. iid 95% from paired copy resampling.")
    print("reference p mean",r.mean(),"range",r.min(),r.max(),"rms SE",np.sqrt(f.mean()),
          "halves standardized mean / sd",delta.mean(),delta.std(ddof=1))
    print("Sparse iid MACs mean and range",sparse.mean(),sparse.min(),sparse.max(),"plus 272 setup.")
    print("Overruns",dict(zip(METHODS,(c>CAPS[:,None]).sum((0,1)).tolist())))
    counts = p["counters"][sl]
    print("Incomplete exact / old",(counts[:,:,0]!=counts[:,:,1]).sum(),(counts[:,:,6]!=counts[:,:,7]).sum())
    print("n exact charges mean min max dense mean; avg roots pieces merged arcs per line")
    for j,n in enumerate(LEVELS):
        cost = c[:,j,0]
        print(n,round(cost.mean()),int(cost.min()),int(cost.max()),round(counts[:,j,2].mean()),
              fmt(counts[:,j,3:6].mean(0)/(n*110)))
    stats = dict(v=v,loss=loss,spent=spent,bias=e,cheap=cheap,cheap_paid=paid_sparse,
                 iid=(measured**2-f).mean(1),diag=diag)
    desc = dict(c=c,r=r,a=a,e=e,cross=cross,count=counts)
    return stats,desc


def diagnostic(boot):
    old,lower,upper,both,new = boot["diag"].T
    print("n256 signed bias ×1000. Old, lower YL, upper FDZ, both, new",
          *(show(x) for x in bounds(1000*boot["diag"]).T))
    print("Fraction |bias| removed vs old: lower, upper, both, new",
          *(show(bounds(1-np.abs(q/old))) for q in (lower,upper,both,new)))
    synergy = old+both-lower-upper
    print("Factorial interaction in bias ×1000",show(bounds(1000*synergy)))
    print("Symmetric contributions to old−both ×1000: lower,upper",
          show(bounds(500*(old-lower+upper-both))),show(bounds(500*(old-upper+lower-both))))


def summarize(g,name,s,d,rows):
    # Bootstrap arrays have shape (1+REPS,budget,method) except the scalar reference variance.
    full = s["v"][:,None]/K
    ratio = s["loss"]/full[:,:,None]
    used = s["loss"]/s["spent"]
    fullci,usedci = bounds(ratio),bounds(used)
    exact = fullci[:,:,0]
    spend = usedci[:,:,0]
    bonf = bounds(np.stack((ratio[:,:,0],used[:,:,0]),axis=2),.05/36)
    sparse = bounds(s["loss"][:,:,0]/s["cheap"])
    cheap_paid = bounds(s["loss"][:,:,0]/s["cheap_paid"])
    real = bounds(s["iid"]/full)
    bias = bounds(s["bias"])
    c = d["c"]
    cross = d["cross"].mean(0)/full[0,:,None]
    mean_charge = c.mean(0)
    mean_work = s["loss"][0]*np.floor(mean_charge/2880)/s["v"][0]
    for j,n in enumerate(LEVELS):
        for h,m in enumerate(METHODS):
            if not PAID[j,h]:
                continue
            p,q,z = fullci[:,j,h],usedci[:,j,h],bias[:,j,h]
            rows.append(dict(sigma=SIGMA[g],base=name,copies=len(c),n=n,cap=n*900000,method=m,
                used_mean=mean_charge[j,h],used_min=int(c[:,j,h].min()),used_max=int(c[:,j,h].max()),
                overruns=int((c[:,j,h]>CAPS[j]).sum()),bias=z[0],bias_lo=z[1],bias_hi=z[2],
                corrected_mse=s["loss"][0,j,h],iid_mse=full[0,j],full=p[0],full_lo=p[1],full_hi=p[2],
                spent=q[0],spent_lo=q[1],spent_hi=q[2],mean_work=mean_work[j,h],
                raw=p[0]+K[j]/NREF,cross=cross[j,h]))
    print(name,"full",*(show(a) for a in exact.T))
    print(name,"paid",fmt(spend[0]),"sparse",fmt(sparse[0]),"max Bonf upper full/paid",fmt(bonf[2].max(0)))
    if name not in ("pool","example","other"):
        return
    print(name,"n bias ×1000 RMSE raw cross full paid mean-cost sparse-cap sparse-paid actual-iid Bonf95 upper(full,paid)")
    for j,n in enumerate(LEVELS):
        print(n,show(bias[:,j,0]*1000),f"{np.sqrt(max(0.,s['loss'][0,j,0])):.7f}",
              f"{exact[0,j]+K[j]/NREF:.4f}",f"{cross[j,0]:.4f}",show(exact[:,j]),show(spend[:,j]),
              f"{mean_work[j,0]:.3f}",show(sparse[:,j]),show(cheap_paid[:,j]),show(real[:,j]),fmt(bonf[2,j]))
    print(name,"exact mean across .9..7.2M",show(bounds(ratio[:,:4,0].mean(1))))
    print("Controls: full ratio by n, paired exact-minus-control mean over n1,2,4,8 and at n256")
    for h,m in enumerate(METHODS[1:],1):
        z = ratio[:,:,0]-ratio[:,:,h]
        print(m,fmt(fullci[0,PAID[:,h],h]),"delta",show(bounds(z[:,:4].mean(1))),
              show(bounds(z[:,-1])) if PAID[-1,h] else "-")
    if name=="pool":
        print("Spending sensitivity: dense, double outer charge, dense+double, all unbounded")
        cc = d["count"][:,:,2]
        outer = 24000+650*110*np.array(LEVELS)
        for spend_cost in (cc,c[:,:,0]+outer,cc+outer):
            v = d["r"]*(1-d["r"])*NREF/(NREF-1)
            print(fmt(s["loss"][0,:,0]/np.mean(v[:,None]/(spend_cost//2880),axis=0)),
                  "overruns",int((spend_cost>CAPS).sum()))
        print("Upper95 pooled full",fmt(exact[2]),"paid",fmt(spend[2]))
        diagnostic(s)


def tails(desc,g):
    r,a,e = (desc[k] for k in ("r","a","e"))
    v = r*(1-r)*NREF/(NREF-1)
    print("Raw largest standardized residual per level; individual count exceeding one iid SD, noise seed, j, predicted, reference, signed z")
    for h,n in enumerate(LEVELS):
        z = e[:,h,0]/np.sqrt(v/K[h])
        pos = np.argmax(abs(z))
        b,j = divmod(int(pos),COPIES)
        print(n,(abs(z)>1).sum(),NAMES[b],2140000+10*g+b,j,f"{a[pos,h,0]:.7f}",f"{r[pos]:.7f}",f"{z[pos]:+.3f}")


def factorial(p,o,g):
    ids = np.arange(6*COPIES).reshape(6,COPIES)[:,:EXTRA].ravel()+g*6*COPIES
    r,v,_,_ = totals(o["hist"][ids])
    print("n256 diagnostic subset first",EXTRA,"per base. Bias×1000 and corrected MSE/full iid, calibrated/uncalibrated")
    changes = p["changes"][ids]
    old = p["forecast"][ids,-1][:,[1,6],0]
    for name,y in zip(("old",*DIAG),[old,*changes.transpose(1,0,2)]):
        z = y-r[:,None]
        print(name,fmt(z.mean(0)*1000,4),fmt((np.mean(z**2,0)-v.mean()/NREF)/(v.mean()/K[-1])))


def design(p,o,g):
    ids = np.arange(6*COPIES).reshape(6,COPIES)[:,:FULL].ravel()+g*6*COPIES
    sub = slice(g*6*FULL,(g+1)*6*FULL)
    r,v,_,_ = totals(o["hist"][ids])
    selected = p["forecast"][ids][...,0][:,[0,3,8],:2]
    pred = p["layout"][sub]
    print("Alternate assignments first",FULL,"per base n=1,8,256. New then old; bias×1e3, corrected ratios")
    for label,a in zip(("selected",*ALT),[selected,*pred.transpose(1,0,2,3)]):
        e = a-r[:,None,None]
        rat = (np.mean(e**2,axis=0)-v.mean()/NREF)*K[[0,3,8],None]/v.mean()
        print(label,"bias",fmt(e.mean(0).T.ravel()*1000),"ratio",fmt(rat.T.ravel()))
    err = pred-r[:,None,None,None]
    rr = (np.mean(err**2,axis=0)-v.mean()/NREF)*K[None,[0,3,8],None]/v.mean()
    print("Alt mean and range at n256 new then old",fmt(rr[:,-1].mean(0)),fmt(rr[:,-1].min(0)),fmt(rr[:,-1].max(0)))
    avg = np.mean(err,axis=1)
    print("n256 signed bias across layouts ×1000",fmt(avg[:,-1].mean(0)*1000),
          "rms layout SD ×1000",fmt(1000*np.sqrt(err[:,:,-1].var(1,ddof=1).mean(0))))


def conditionals(p,o,g):
    print("Conditional diagnostics. Method order",COND,". Corrected stratified MSE ratio at equal iid allocation in each ordered family.")
    sub = slice(g*6*FULL,(g+1)*6*FULL)
    m,h = o["family_hist"][sub].sum(1).transpose(1,0,2)
    q = h/m
    v = q*(1-q)*m/(m-1)
    e = p["family"][sub]-q[:,None,:]
    loss = e**2-(v/m)[:,None,:]
    print("n256 first",FULL,"per base, true families 720, iid k",K[-1]//720,
          "ref min",m.min(),"bias",fmt(e.mean((0,2)),6),
          "ratio",fmt(loss.mean((0,2))*(K[-1]//720)/v.mean()))
    ids = slice(g*6*COPIES,(g+1)*6*COPIES)
    m,h = o["hist"][ids].sum(1).transpose(1,0,2)
    q = h/m
    v = q*(1-q)*m/(m-1)
    wt = np.bincount(role(CODES))/720
    for l,n in enumerate((8,256)):
        e = p["role"][ids,l]-q[:,None,:]
        loss = e**2-(v/m)[:,None,:]
        print(n,"24 cells k×arriving rank, population-weighted corrected RMSE",
              fmt(np.sqrt((loss.mean(0)*wt).sum(1)),6))
        if n==256:
            print("k=3..10 exact signed bias by incoming rank 3/2/1 ×1000")
            for k,z in enumerate(e[:,0].mean(0).reshape(8,3),3):
                print(k,fmt(z*1000,4))
            print("last position true then conditional forecasts for third, second, first")
            print("ref",fmt(q[:,-3:].mean(0),6))
            for key,z in zip(COND,p["role"][ids,l,:,-3:].mean(0)):
                print(key,fmt(z,6))


def timing(p,o):
    data = read(ROOT/"timing.npz")
    w = np.median(data["timing"],3)
    print("Per-model median of 3 calls, 2 copies/base/sigma and clean, mean over 30. Warm milliseconds.")
    print("n, wall exact old iid reuse lattice stagger, CPU same, speedup old/exact p10 median p90")
    for j,n in enumerate(LEVELS):
        speed = w[:,j,1,0]/w[:,j,0,0]
        print(n,fmt(1000*w[:,j,:,0].mean(0),4),fmt(1000*w[:,j,:,1].mean(0),4),
              fmt(np.quantile(speed,[.1,.5,.9])))
    print("Cold geometry ms exact old iid-reuse lattice stagger increment and new bytes")
    for n,a,b in zip(LEVELS,data["cold"],data["storage"]):
        print(n,fmt(a[:,0]*1000),b)
    print("Throughput-only sensitivity: k_wall=floor(k*exact_time/iid_time) by base at each cap.")
    print("Linear scaling with cached geometry ignores fixed overhead and machine noise. No wall confidence claim.")
    for g in range(2):
        a = w[g*12:(g+1)*12].reshape(6,2,9,-1,2).mean(1)
        ids = slice(g*6*COPIES,(g+1)*6*COPIES)
        r,v,_,_ = totals(o["hist"][ids])
        y = p["forecast"][ids,:,0,0]
        loss = ((y-r[:,None])**2-v[:,None]/NREF).mean(0)
        for m,title in ((2,"fresh"),(3,"reuse")):
            k = np.maximum(1,np.floor(K*a[:,:,0,0]/a[:,:,m,0]))
            denom = (v.reshape(6,COPIES).mean(1)[:,None]/k).mean(0)
            print(SIGMA[g],title,fmt(loss/denom))


def report():
    p,o = [read(ROOT/f"{key}.npz") for key in ("forecast","observed")]
    np.testing.assert_equal(p["model"],o["model"])
    print("Forecast and observed digest",digest(p),digest(o))
    print("Pointwise 95% paired copy resamples",REPS,BOOT,"Bonferroni sensitivity 36 endpoints separately per scope")
    print("Depths",LEVELS,"cap MACs",CAPS,"iid k",K,"iid replicates",IID)
    rng = np.random.default_rng(BOOT)
    rows = []
    for g in range(2):
        stats,desc = panel_data(p,o,g)
        pool = {}
        zoo = {}
        for b,name in enumerate(NAMES):
            ids = slice(b*COPIES,(b+1)*COPIES)
            rep = bootstrap(rng,{k:v[ids] for k,v in stats.items()},COPIES)
            summarize(g,name,rep,{k:v[ids] for k,v in desc.items()},rows)
            for key,val in rep.items():
                if not b:
                    pool[key] = val/6
                    zoo[key] = np.zeros_like(val)
                else:
                    pool[key] += val/6
                    zoo[key] += val/5
            del rep
        summarize(g,"other",zoo,{k:v[COPIES:] for k,v in desc.items()},rows)
        summarize(g,"pool",pool,desc,rows)
        del pool,zoo
        tails(desc,g)
        factorial(p,o,g)
        design(p,o,g)
        conditionals(p,o,g)
    print("Clean models, N",NCLEAN,"truth [approx 95% iid], all forecasts, error in iid SD")
    r,v,_,t = totals(o["hist"][-6:])
    assert (t==NCLEAN).all()
    for b,name in enumerate(NAMES):
        y = p["forecast"][b-6,:,0,0]
        print(name,f"{r[b]:.7f} ± {1.96*np.sqrt(v[b]/NCLEAN):.7f}",fmt(y,7),"z",fmt((y-r[b])/np.sqrt(v[b]/K)))
    with (ROOT/"scores.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Score rows",len(rows))
    if (ROOT/"timing.npz").exists():
        timing(p,o)
    print("Score CPU",process_time())


if __name__=="__main__":
    report()
