"""Fresh interleaved timings for frozen solver, iid and point competitors. Post hoc."""
import os
import sys
from time import process_time

import numpy as np

from common import CAPS,RANK,ROOT,STREAM,dev,read,weights,write
from direct import fast,state
from forecast import INDEX
from timing import call,timed

GROUPS=(1,0,2,4,6,12)
CASES=tuple((g,method,b) for g in GROUPS for method in ("refined","plain")
            for b in ((RANK if g==1 else (3,6,8) if g<3 else (3,6)) if method=="refined"
                      else (range(4) if g==1 else (2,3))))
POINTS=("stagger","lattice","lattice4","lattice8")


def expected(pred,b,method):
    if method in ("lattice4","lattice8"):
        return pred["wide"][:,b,1 if method=="lattice4" else 2,0]
    return pred["table"][:,b,INDEX[method],0]


def measure(start):
    test=start<0
    count=1 if test else 48
    cap=read(ROOT/"bracket.npz")["center"]
    target=np.array([cap[INDEX[m],b,0] for _,m,b in CASES])
    pred={} if test else {g:read(ROOT/f"pred{g:02}.npz") for g in GROUPS}
    # Prime all geometry exactly once, using a development model.
    base=dev()
    for m,b in sorted(set((method,b) for _,name,b in CASES for method in (name,*POINTS))):
        call(base,m,b)
    rows=STREAM(2248041).permutation(192)[start:start+count] if not test else [0]
    ns=np.zeros((count,len(CASES),2),np.int32)
    times=np.full((*ns.shape,6),np.nan)
    load=[]
    for r,i in enumerate(rows):
        rng=STREAM([2258042 if test else 2248042,i])
        models={g:base if test else weights(g,i) for g in GROUPS}
        gen={g:state(STREAM([2258040 if test else 2248040,g,i])) for g in GROUPS}
        for j in rng.permutation(len(CASES)):
            g,m,b=CASES[j]
            w=models[g]
            flat=w.flat()
            names=(m,"iid",*POINTS) if g==1 else (m,"iid",*POINTS[:2])
            for rep in range(2):
                for t in rng.permutation(len(names)):
                    name=names[t]
                    if t==1:
                        elapsed,hit=timed(fast,flat,None,int(target[j]),gen[g])
                        ns[r,j,rep]=hit
                    else:
                        elapsed,v=timed(call,w,name,b)
                        if not test:
                            y=expected(pred[g],b,name)[i]
                            assert abs(y-v)<1e-12,(i,g,b,name,v,y)
                    times[r,j,rep,t]=elapsed
        load.append(os.getloadavg())
        if test or r%8==7:
            print("starts",r+1,"CPU",round(process_time(),2),"load",load[-1][0],flush=True)
    if test:
        print("development timing per pass (ms)",np.nansum(times)/2e6)
        return
    write(ROOT/".cache"/f"lat{start}.npz",rows=rows,times=times,hits=ns,load=np.array(load))
    if start==144:
        blocks=[read(ROOT/".cache"/f"lat{a}.npz") for a in range(0,192,48)]
        whole={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        order=whole.pop("rows")
        np.testing.assert_array_equal(np.sort(order),np.arange(192))
        write(ROOT/"replicate.npz",**{k:v[np.argsort(order)] for k,v in whole.items()},target=target)


def score(p):
    from wall_score import table,resample
    from scores import ci,report,simultaneous
    data=read(ROOT/"replicate.npz")
    idx=resample(192)
    print("\nPost hoc warm replay. Time and error of point controls relative to each solver, at cached geometry.")
    print("Load p10/50/90",np.percentile(data["load"][:,0],[10,50,90]))
    rows=[]
    family=[]
    for j,(g,m,b) in enumerate(CASES):
        q=p[g]
        t=data["times"][:,j]
        n=data["target"][j]
        e=q.errors(b,m)
        speeds=t[:,:,0]/t[:,:,1]
        count=n*np.median(speeds)
        matched=n*np.median(speeds[idx],axis=(1,2))
        y=data["hits"][:,j]/n
        direct=((y-q.r[:,None])**2).mean(1)-q.se**2
        w=q.boot
        risk=e.mean()*count/q.v.mean()
        bootrisk=((w@e)/(w@q.v))*matched
        lo,hi=ci(bootrisk)
        row=dict(group=g,method=m,cap=CAPS[b],n=n,matched=count,warm=risk,warm_lo=lo,warm_hi=hi,
                 empirical=direct.mean()*n/q.v.mean(),trial_time=np.median(1/speeds))
        parts=[]
        for a,name in enumerate(POINTS,2):
            f=expected(vars(q.d),b,name)
            est=(f-q.r)**2-q.se**2
            r=t[:,:,a]/t[:,:,0]
            if g!=1 and a>=4:
                assert np.isnan(r).all()
                continue
            assert np.isfinite(r).all() and np.isfinite(f).all()
            tm=np.median(r)
            err=est.mean()/e.mean()
            ts=np.median(r[idx],axis=(1,2))
            es=(w@est)/(w@e)
            for metric,z,u in [("time",tm,ts),("error",err,es)]:
                key=name+"_"+metric
                row[key]=z
                row[key+"_lo"],row[key+"_hi"]=ci(u)
            if g==1 and a>=4:
                parts.append(f"{name} t {report(tm,ts)} loss {report(err,es)}")
                if m=="refined" and a==5:
                    family.extend([(tm,ts),(err,es)])
        print(g,m,CAPS[b],"vs iid",report(risk,bootrisk),"matched",round(count),*parts)
        rows.append(row)
    z,v=zip(*family)
    print("Lattice 8x / refined joint upper over eight time and eight MSE comparisons",
          simultaneous(np.array(z),np.stack(v,1)).reshape(-1,2))
    table(ROOT/"replicate.tsv",rows)


if __name__=="__main__":
    if sys.argv[1]=="score":
        from scores import Panel
        score({g:Panel(g) for g in GROUPS})
    else:
        measure(-1 if sys.argv[1]=="dev" else int(sys.argv[1]))
