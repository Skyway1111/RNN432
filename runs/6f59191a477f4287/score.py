"""Open the reference only after all estimates are fixed. Paired means first, ratios second."""
from pathlib import Path
import numpy as np
from audit import NAMES, COLUMNS
from design import MULT
from extras import plan
from stats import HERE, CAP, LEVEL, band, loss, resample, show, truth

METHODS = (*NAMES,"Fsafe","H")


def read():
    main, iid, extra = [], [], []
    for start in range(32,192,40):
        with np.load(HERE/f"raw-{start}-{start+40}.npz") as f:
            np.testing.assert_array_equal(f["starts"],2160000+np.arange(start,start+40))
            assert tuple(f["methods"]) == NAMES and tuple(f["columns"]) == COLUMNS
            main.append(f["data"])
            iid.append(f["iid"])
    for start in range(32,192,80):
        with np.load(HERE/f"extra-{start}-{start+80}.npz") as f:
            np.testing.assert_array_equal(f["starts"],2160000+np.arange(start,start+80))
            extra.append(f["data"])
    data, iid, x = map(np.concatenate,(main,iid,extra))
    assert data.shape == (160,4,4,2,len(NAMES),len(COLUMNS))
    assert x.shape == (160,4,4,2,70)
    f = x[...,15:22].copy()
    assert np.isnan(f[:,:,2:]).all()
    f[:,:,2:] = data[:,:,2:,:,NAMES.index("F")]
    h = x[...,1:8]+x[...,8:15]
    h[...,0] = x[...,0]
    data = np.concatenate([data, f[...,None,:], h[...,None,:]],axis=-2)
    assert np.isfinite(data).all() and np.all(data[...,2] <= data[...,3])
    assert np.all(data[...,6] <= data[...,1])
    assert np.all(data[...,1] <= CAP[None,None,:,None,None])
    full = data[...,2] == data[...,3]
    assert np.all(data[...,6][full] == data[...,1][full])
    same = x[...,22:].reshape(*x.shape[:-1],3,2,8)
    return data, iid, same


def select(x, comparisons):
    def pick(name):
        return x[..., METHODS.index(name)]
    return np.stack([pick(a) - (pick(b) if b else 0.) for a,b in comparisons],axis=-1)


def labels(tests):
    return [f"{a}-{b}" if b else a for a,b in tests]


def family(a,b,tests,pooled=False):
    x,y = select(a,tests), select(b,tests)
    if pooled:
        x,y = x.mean((0,1)), y.mean((1,2))
    result = band(x,y)
    show(result,labels(tests))
    return result


def by_fork(z):
    print("Same histories, no stops. Dispersion within each start across four layouts.")
    print("Each variance times its planned count and mean active work/row excluding fixed setup.")
    print("Ratio of pooled mean products. Simultaneous over k and P/G, A/G. No elapsed interpretation.")
    # Axes: start, rep, cap, scale, method, statistic, k.
    miss, cost = z[...,0,:], z[...,1,:]
    n = np.array([plan(int(i))[0]*MULT for i in LEVEL])[None,:,None,None,:]
    prices = cost.mean(axis=1)
    v = miss.var(axis=1,ddof=1)
    product = (prices*n*v).mean((1,2))
    mu, samples = resample(product,5198002)
    point = (mu[1:]/mu[:1]).T
    draws = (samples[:,1:]/samples[:,0:1]).transpose(0,2,1)
    ci = band(point,draws)
    print("k  mean G P A costs  P/G A/G variance*cost  P/G A/G variance only")
    total = (v*n).mean((0,1,2))
    for i, row in enumerate(ci):
        fields = [f"{m:.5f}[{l:.5f},{u:.5f}]" for m,l,u in row]
        print(i+2, *np.round(prices[...,i].mean((0,1,2)),1), *fields,
              *(total[1:,i]/total[0,i]).round(5))
    print("Per-cap/scale same-history variance times cost P/G, A/G by k from 2..9")
    by = (prices*n*v).mean(0)
    for j,n0 in enumerate(LEVEL):
        for s in range(2):
            for r in (1,2):
                print(n0,(.002,.004)[s],("G","P","A")[r],*(by[j,s,r]/by[j,s,0]).round(4))
    # Mechanism diagnostic for removal and cancellation: D is each change in
    # weighted misses averaged across roles. The reference cancels from variances.
    model = miss @ (MULT/240.)
    centered = model - model.mean(axis=1,keepdims=True)
    scaled = (CAP//2880)[None,None,:,None]/3
    for i in (1,2):
        d = centered[...,i]-centered[...,0]
        dsq, cross = (d*d*scaled).sum(1), (2*d*centered[...,0]*scaled).sum(1)
        v0 = (centered[...,0]**2*scaled).sum(1)
        np.testing.assert_allclose(dsq+cross,(centered[...,i]**2*scaled).sum(1)-v0,atol=1e-10)
        vec = np.stack((dsq,cross,dsq+cross,v0),axis=-1).mean((1,2))
        m,b = resample(vec,5198003)
        print(("P","A")[i-1],"relative to G fixed-layout variance")
        show(band(m[:3]/m[-1],b[:,:3]/b[:,3:]),["Var(D)","2Cov(D,G)","sum"])


def analyze(data, iid, same, halves, write=True):
    est = data[...,0]
    m, halves_m, v, errors = loss(est,halves)
    z = np.concatenate([m.mean(1),v[:,0]],-1)
    avg, sim = resample(z,5198001)
    a = avg[...,:-1]/avg[...,-1:]
    b = sim[...,:-1]/sim[...,-1:]
    print("Fresh direction 3, terminals 2160032..2160191, 4 independent layouts, 2 scales.")
    print("Direction, starts and references are development. All cells retained. N=2^22.")
    print("Rows n=1,4,16,64 then sigma=.002,.004. Cap=2.16M*n. MSE/dense iid.")
    print("Methods",*METHODS)
    print(a.reshape(-1,len(METHODS)).round(5))
    print("Arithmetic mean across eight cap-scale ratios")
    print(" ".join(f"{name}={r:.6f}" for name,r in zip(METHODS,a.mean((0,1)))))
    print("Max change with independent half-products", np.max(np.abs(
        (m-halves_m).mean((0,1))/v.mean((0,1)))))
    print("Paired differences max change", np.max(np.abs(
        (m-m[...,:1]-(halves_m-halves_m[...,:1])).mean((0,1))/v.mean((0,1)))))
    print("Reference RMS SE .002/.004", np.sqrt(v[:,0,0,:,0].mean(0)*750/(2**22)))
    print("Signed errors by method")
    print(errors.mean((0,1)).reshape(-1,len(METHODS)).round(7))
    print("B1 joint 95% family, 32 comparisons, 20k whole-start resamples PCG64 5198001")
    reg = [("G",None),("G","A"),("P","G"),("F","G")]
    bounds = family(a,b,reg)
    print("Common G upper<.75 caps",np.sum((bounds[...,0,2]<.75).all(1)))
    print("Common A better than G caps",np.sum((bounds[...,1,1]>0).all(1)))
    print("B2 joint 95% family, four pooled comparisons")
    pooled = [("P","G"),("F","G"),("P","E8"),("G","A")]
    family(a,b,pooled,True)
    print("Secondary joint cellwise 95% family")
    tests = [("J","E8"),("J","A0"),("P","J"),("G","J"),("P","PlainP"),
             ("Fsafe","G"),("Fsafe","Pair"),("H","G"),("H","P"),("DP","DG"),("DF","DG")]
    family(a,b,tests)
    print("Secondary pooled joint 95% family")
    family(a,b,tests+[("F720","F"),("Fsafe","F"),("H","J")],True)
    print("Joint pooled MSE ratios over all methods")
    family(a,b,[(t,None) for t in METHODS], True)
    print("Active iid diagnostic, mean-cost floor draws, excluding RNG and fixed setup")
    print("Mean/low/high active forward work from 8192 draws per model",iid.mean(),iid.min(),iid.max())
    budget = CAP[None,None,:,None,None]
    active = v * (budget//2880) / (budget//iid[:,None,None,:,None])
    w = np.concatenate([m.mean(1),active[:,0]],-1)
    val, draws = resample(w,5198001)
    family(val[...,:-1]/val[...,-1:],draws[...,:-1]/draws[...,-1:],
           [(t,None) for t in ("G","A","P","Fsafe","H")])
    print("Accounting: all charged <=cap. A partial row consumes the balance of its engine's subcap.")
    print("For each method and level: planned rows, points, setup/cap, paid/cap, stops of 1280, min completion,")
    print("MSE/actual-work dense iid .002 and .004. For H one or both engines may stop.")
    spent = v*(budget//2880) / (data[...,1]//2880)
    paid = m.mean((0,1))/spent.mean((0,1))
    for i,name in enumerate(METHODS):
        for j,n in enumerate(LEVEL):
            t = data[:,:,j,:,i]
            print(name, n, int(t[0,0,0,3]),int(t[0,0,0,5]),round(t[...,4].mean()/CAP[j],5),
                  round(t[...,1].mean()/CAP[j],5), int((t[...,2]<t[...,3]).sum()),
                  round((t[...,2]/t[...,3]).min(),5), *paid[j,:,i].round(5))
    print("Pooled ratio at actual work", " ".join(
        f"{name}={r:.5f}" for name,r in zip(METHODS,paid.mean((0,1)))))
    per_start = z[...,:-1]/z[...,-1:]
    if write:
        rows = np.column_stack([np.repeat(2160032+np.arange(len(z)),8),
                                np.tile(np.repeat(CAP,2),len(z)),np.tile([.002,.004],4*len(z)),
                                per_start.reshape(-1,len(METHODS))])
        np.savetxt(HERE/"by-start.csv",rows,fmt=["%d","%d","%.3f"]+["%.8g"]*len(METHODS),
                   delimiter=",",header="start,cap,sigma,"+",".join(METHODS),comments="")
    print("Counts of starts with negative four-layout mean MSE contrast. Descriptive only.")
    contrasts = [("G","A"), ("P","G"), ("Fsafe","G"), ("P","J"), ("H","G")]
    print(*labels(contrasts))
    print((select(per_start,contrasts)<0).sum(0).reshape(-1,len(contrasts)))
    loo = avg*len(z)-z
    leave = select(loo[...,:-1]/loo[...,-1:],pooled).mean((1,2))
    print("Leave-one-start-out B2 ranges", np.stack((leave.min(0),leave.max(0)),1).round(6))
    by_fork(same)


if __name__ == "__main__":
    main, iid, same = read()
    analyze(main,iid,same,truth(3,np.arange(32,192)))
