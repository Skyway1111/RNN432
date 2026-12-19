"""Timing-based iid risks plus rates from the validation brackets."""
import csv
from functools import cache
import numpy as np

from common import CAPS, ROOT,STREAM,read
from scores import REPS,boot,ci,report,ratio
from timing import TIME,MECH,valid


@cache
def resample(n):
    v=np.tile(np.arange(n),REPS)
    return np.repeat(v,np.rint(n*boot(n)).astype(int).ravel()).reshape(REPS,n)


def interp(n,t):
    """n at t=1; t is a matrix of iid/solver ratios at three sample counts."""
    t=np.maximum.accumulate(t,axis=-1)
    d=np.maximum(np.diff(t,axis=-1),1e-9)
    mid=np.where(t[...,1]>=1,n[0]+(n[1]-n[0])*(1-t[...,0])/d[...,0],
                 n[1]+(n[2]-n[1])*(1-t[...,1])/d[...,1])
    return np.where(t[...,0]>1,n[0]/t[...,0],np.where(t[...,2]<1,n[2]/t[...,2],mid))


def latency(p):
    t=read(ROOT/"timing.npz")
    pair=read(ROOT/"paired.npz")
    br=read(ROOT/"bracket.npz")
    assert pair["times"].shape==(192,4,len(CAPS),2,2)
    print("\nElapsed time. One core, solver and fresh Gaussian float64 iid interleaved.")
    print("First calls (ms) refined rank gap plain lattice",np.round(t["first"]/1e6,3))
    print("Load p10 median p90 calibration, paired and check:",
          *[np.round(np.percentile(a["load"][:,0],[10,50,90]),2) for a in (t,pair,br)])
    bank=np.median(t["curve"],axis=0)
    print("Median ns/row at 65536, fresh64 bank64 fresh32",bank[:,20]/65536)
    print("Warm sample count = calibrated n times paired median solver:iid time (192 starts, 2 trials each).")
    print("Standalone count interpolates 16 new construction-included direct brackets. Out-of-bracket counts use endpoint slope.")
    print("Ratios and paired 95% intervals, central warm n, direct bracket iid/solver at .55x,1x,1.6x.")
    rows=[]
    simple=[]
    w=p.boot
    idx=resample(p.m)
    idc=STREAM(2247006).integers(16,size=(REPS,16))
    out=0
    for j,method in enumerate(MECH):
        wins=[0,0]
        for b,cap in enumerate(CAPS):
            if not valid(method,b):
                continue
            loss=p.errors(b,method)
            scale=loss.mean()/p.v.mean()
            draws=(w@loss)/(w@p.v)
            ref=pair["n"][j,b]
            trial=pair["times"][:,j,b]
            rel=trial[:,:,0]/trial[:,:,1]
            n0=ref*np.median(rel)
            nboot=ref*np.median(rel[idx],axis=(1,2))
            warm=scale*n0
            win_dist=draws*nboot
            wl,wu=ci(win_dist)
            wins[0]+=int(wu<1)
            cold_boot=None
            verified=[]
            brackets=[]
            for h in (0,1):
                rr=br["iid"][:,j,b,h]/br["mech"][:,j,b,h,None]
                n=br["n"][j,b,h]
                rates=np.median(rr,axis=0)
                brackets.append(rates)
                out+=int(rates[0]>1 or rates[-1]<1)
                verified.append(interp(n,rates))
                if h:
                    cold_boot=interp(n,np.median(rr[idc],axis=1))
            cold=scale*verified[1]
            cl,cu=ci(draws*cold_boot)
            wins[1]+=int(cu<1)
            raw=t["timing"][:,j,b]
            nbank=[np.interp(np.median(raw[:,0]),np.maximum.accumulate(x),t["sizes"]) for x in bank]
            q=pair["sample"][:,j,b]/ref
            paid_loss=np.mean((q-p.r[:,None])**2,axis=1)-p.se**2
            variable=(p.v[:,None]/(ref*rel)).mean(1)
            print(f"{method:7} {cap/1e6:5.1f} {warm:6.3f} [{wl:.3f},{wu:.3f}]  {cold:6.3f} [{cl:.3f},{cu:.3f}] n={n0:8.0f}",
                  np.round(brackets[0],2))
            row=dict(method=method,cap=cap,initial_n=ref,matched_n=n0,warm=warm,warm_lo=wl,warm_hi=wu,
                     cold_n=verified[1],cold=cold,cold_lo=cl,cold_hi=cu,verify_n=verified[0],
                     verify_ratio=verified[0]*scale,fresh64=scale*nbank[0],cached64=scale*nbank[1],fresh32=scale*nbank[2],
                     empirical_initial=loss.mean()/paid_loss.mean(),analytic_initial=scale*ref,
                     per_model=loss.mean()/variable.mean(),break_even_n=1/scale)
            for h,label in enumerate(("warm","cold")):
                for cut,r in zip(("lower","center","upper"),brackets[h]):
                    row[label+"_"+cut]=r
            for a,key in [(trial[...,0],"warm_us"),(raw[:,1],"cold_us"),(trial[...,1],"iid_us")]:
                for pct in (10,50,90):
                    row[f"{key}_{pct}"]=np.percentile(a,pct)/1000
            # Select a competitor by time and grid size alone, prior to scoring.
            candidates=[]
            for multiple in (1,2,4,8):
                k=TIME.index("lattice"+(str(multiple) if multiple>1 else ""))
                use=np.median(t["timing"][:,k,b,0])
                if use<=np.median(raw[:,0]):
                    candidates.append((multiple,use))
            row.update(lattice_factor=0,lattice_us=np.nan,lattice_ratio=np.nan,lattice_lo=np.nan,lattice_hi=np.nan,
                       lattice_time=np.nan,lattice_time_lo=np.nan,lattice_time_hi=np.nan)
            if candidates:
                factor,use=candidates[-1]
                y=p.kept(b,"lattice") if factor==1 else p.d.wide[:,b,(2,4,8).index(factor),0]
                assert np.isfinite(y).all()
                l=(y-p.r)**2-p.se**2
                ll,lh=ci((w@loss)/(w@l))
                name="lattice"+(str(factor) if factor>1 else "")
                perf=t["timing"][:,TIME.index(name),b,0]/raw[:,0]
                tl,th=ci(np.median(perf[resample(len(perf))],axis=1))
                row.update(lattice_factor=factor,lattice_us=use/1e3,lattice_ratio=loss.mean()/l.mean(),
                           lattice_lo=ll,lattice_hi=lh,lattice_time=np.median(perf),
                           lattice_time_lo=tl,lattice_time_hi=th)
            rows.append(row)
        print("wins warm, cold",wins)
    print("Direct check cells outside bracket",out,"/64")
    for j,name in enumerate(TIME):
        for b,cap in enumerate(CAPS):
            if not valid(name,b):
                continue
            values=t["timing"][:,j,b]/1e3
            simple.append(dict(method=name,cap=cap,**{
                f"{label}_{pct}":np.percentile(values[:,i],pct)
                for i,label in enumerate(("warm_us","cold_us")) for pct in (10,50,90)}))
    return rows,simple


def table(path,rows):
    with path.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n",restval="nan")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,".9g") if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
