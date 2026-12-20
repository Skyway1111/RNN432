"""Exploratory transfer to direction zero. Factorial averaging preserves paired start blocks."""
from time import perf_counter, process_time
import sys
import numpy as np
from scipy.special import ndtri

from audit import rates, integrate, record, P, TILT
from design import GC, MULT, PC, PREFIX, lines
from experiments import conditional_integral as ci, gap_lines
from az import panel
from rules import LINE, NODE, SETUP, points, trials
from stats import HERE, LEVEL, CAP, N, band, resample, rng, show, truth

EARLY = 12
LATE = 4
FRACTION = MULT[:4].sum()/240


def schedule(n):
    base = rates(n)[0]
    nominal = GC*MULT*base
    cap = 2160000*n
    early_cap = SETUP + int((cap-2*SETUP)*nominal[:4].sum()/nominal.sum())
    cost = (PREFIX+(PC-PREFIX)*P/8)[:4]
    target = .94*(early_cap-SETUP)
    count = np.maximum(1,np.rint(target/np.sum(np.sqrt(cost)*MULT[:4])/np.sqrt(cost))).astype(int)
    while count@(MULT[:4]*cost) > .998*(early_cap-SETUP) and count.max()>1:
        count[np.argmax(count*np.sqrt(cost)*(count>1))] -= 1
    late, early = base.copy(), base.copy()
    early[4:] = late[:4] = 0
    return early_cap, cap-early_cap, early, np.r_[count,np.zeros(4,int)], late


def evaluate(pair,b,n,er=EARLY,lr=LATE,smoke=False):
    ce,cl,ge,pe,gl = schedule(n)
    key = 5190090 if smoke else 5195100
    values = []
    for engine, (reps, cap, num) in enumerate([(ge,ce,er),(pe,ce,er),(gl,cl,lr)]):
        block = []
        for rep in range(num):
            unit,idx,q,coef,_,imp = lines(reps,rng(key+engine,b,n,rep),TILT)
            x = ndtri(unit*ci.TOP)
            setup = SETUP+LINE*len(x)
            if engine == 1:
                spec,t = trials(x,idx,q,rng(key+3,b,n,rep),P[idx[:,2]-2],.65,"edge")
                setup += NODE*len(t)
                fn = lambda w, budget: points(w,x,spec,t,budget)
            else:
                fn = lambda w, budget: integrate(w,x,idx,budget)
            out = []
            for w in pair:
                result = fn(w,cap-setup)
                if smoke:
                    assert ((idx[:,2]>=6)==(engine==2)).all()
                    np.testing.assert_allclose(coef.sum(),(200 if engine==2 else 40),atol=1e-10)
                    allrows = fn(w,2**45)
                    end = np.searchsorted(np.cumsum(allrows[:,1]),cap-setup,side="right")
                    np.testing.assert_array_equal(result[:end],allrows[:end])
                    assert not result[end:].any()
                out.append(record(result,cap,setup,coef,imp,len(t) if engine==1 else 0))
            block.append(out)
        values.extend(block)
    return np.array(values)


def score(data):
    assert data.shape == (160,4,2*EARLY+LATE,2,7)
    p = truth(0,np.arange(32,192)).mean(-1)
    v = p*(1-p)*N/(N-1)
    early = data[:,:,:2*EARLY].reshape(160,4,2,EARLY,2,7)
    late = data[:,:,2*EARLY:]
    assert np.all(early[...,1].max(axis=3)+late[...,1].max(axis=2)[:,:,None,:] <= CAP[None,:,None,None])
    e = early[...,0][:,:,:,:,None,:]
    l = late[...,0][:,:,None,None,:,:]
    pred = FRACTION*e+(1-FRACTION)*l
    err = (pred-p[:,None,None,None,None,:])**2 - v[:,None,None,None,None,:]/N
    loss = err.mean((3,4))
    diag = err[:,:,:,np.arange(EARLY),np.arange(EARLY)%LATE,:].mean(3)
    early_var = early[...,0].var(axis=3,ddof=1)*FRACTION**2
    den = v[:,None,:]/(CAP//2880)[None,:,None]
    raw = np.concatenate([loss,early_var,diag,den[:,:,None,:]],axis=2)
    mu,z = resample(raw,5198005)

    def project(x):
        g,h,vg,vp,dg,dh,ref = np.moveaxis(x,-2,0)
        diff = (h-g)/ref
        pooled = np.stack((diff.mean((-2,-1)),(vp/ref).mean((-2,-1))/(vg/ref).mean((-2,-1))),-1)
        return pooled,diff,np.stack([g/ref,h/ref,vg/ref,vp/ref,(dh-dg)/ref],-1)
    q,t,a = project(mu)
    b,s,_ = project(z)
    print("Direction zero crossover. 12 early x 4 late layouts per start. 160 start blocks.")
    print("G, H, early G variance, early P variance and paired diagonal H-G in full iid units")
    print(a.reshape(-1,5).round(6))
    print("Mean ratios",a.mean((0,1)).round(6))
    print("Joint pooled family, then joint cell family, 20k start bootstraps PCG64 5198005")
    show(band(q,b),["H-G","early P/G variance"])
    show(band(t[...,None],s[...,None]),["H-G"])
    print("All subcaps passed, paid fraction and stops by cap per engine")
    for j,n in enumerate(LEVEL):
        ce,cl,ge,pe,gl = schedule(int(n))
        print("n",n,"early cap",ce,"late cap",cl,"G P G-late reps",ge[:4],pe[:4],gl[4:])
        for name, block,c in [("G",early[:,j,0],ce),("P",early[:,j,1],ce),("late",late[:,j],cl)]:
            print(name, round(block[...,1].mean()/c,5), (block[...,2]<block[...,3]).sum(),
                  "of",block[...,0].size,"min completion",round((block[...,2]/block[...,3]).min(),5))
    print("Pooled mean signed bias G H", (pred.mean((3,4))-p[:,None,None,:]).mean((0,1,3)))
    paid = early[...,1][:,:,:,:,None,:]+late[...,1][:,:,None,None,:,:]
    vpaid = (v[:,None,None,None,None,:]/(paid//2880)).mean((3,4))
    def actual(z):
        return (z[...,0,:,:]/z[...,1,:,:]).mean((-3,-1))
    mu,sims=resample(np.stack([loss,vpaid],2),5198005)
    ratios=actual(mu)
    samples=actual(sims)
    show(band(np.r_[ratios,ratios[1]-ratios[0]],
              np.c_[samples,samples[:,1]-samples[:,0]]),
         ["actual spend G","actual spend H","actual spend H-G"])
    print("Starts with smaller crossed MSE for H", (loss[:,:,1]<loss[:,:,0]).sum(0))
    # Closed form by independence of the early and late layout seeds.
    me = e.mean(3).squeeze(3)
    ml = l.mean(4).squeeze(3)
    squared = (FRACTION*me+(1-FRACTION)*ml-p[:,None,None,:])**2
    ve = early[...,0].var(3)*FRACTION**2
    vl = late[...,0].var(2)[:,:,None,:]*(1-FRACTION)**2
    np.testing.assert_allclose(squared+ve+vl-v[:,None,None,:]/N,loss,rtol=0,atol=1e-15)
    print("Independent variance-plus-squared-bias identity passes all starts and cells")


if __name__ == "__main__":
    tic=perf_counter()
    cmd = sys.argv[1]
    path = HERE/"crossover.npz"
    pair = np.stack([gap_lines.perturbed(panel.terminals(),0,s) for s in (0,1)],axis=1)
    if cmd == "smoke":
        for n in LEVEL:
            print(*schedule(int(n)))
            a=evaluate(pair[1],1,int(n),smoke=True)
            print("smoke",n,a.shape,"elapsed",round(perf_counter()-tic,2),"cpu",process_time())
    elif cmd == "collect":
        data = []
        for b in range(32,192):
            data.append([evaluate(pair[b],b,int(n)) for n in LEVEL])
            if b==32 or (b+1)%8==0:
                print("crossover",b,round(perf_counter()-tic,2),round(process_time(),2),flush=True)
        np.savez_compressed(path,data=data,starts=2160000+np.arange(32,192))
    elif cmd in ("score","recheck"):
        with np.load(path) as f:
            np.testing.assert_array_equal(f["starts"],2160000+np.arange(32,192))
            data=f["data"]
        if cmd=="recheck":
            for b in (32,191):
                for j,n in enumerate(LEVEL):
                    z=evaluate(pair[b],b,int(n),1,1)
                    np.testing.assert_array_equal(z,data[b-32,j,[0,EARLY,2*EARLY]])
            print("Bitwise repeated first early and late layouts at both endpoint starts, all caps")
        score(data)
