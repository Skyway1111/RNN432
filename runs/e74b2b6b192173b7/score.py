"""Hardware summaries from paired archived measurements. No predictions or labels needed."""
import csv
import sys
import numpy as np
from price import D, Prices, bank_envelope, blocks, read

LADDER = [900000<<i for i in range(9)]
JOINT = [2160000<<i for i in (0,2,4,6)]
CAPS = LADDER+JOINT


def save(name,labels,rows):
    with (D/(name+".tsv")).open("w") as f:
        w = csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(labels.split())
        for row in rows:
            assert len(labels.split())==len(row),(name,len(labels.split()),len(row))
            w.writerow([f"{x:.9g}" if isinstance(x,(float,np.floating)) else str(x) for x in row])


def run_tests(p,t):
    result = {}
    if p.cap in LADDER[:4]:
        fresh = p.quote("switch",times=t)
        bank = p.quote("switch","bank",times=t)
        result["P1_fresh"] = (fresh*2880/p.cap,"<",1.25)
        result["P1_bank"] = (bank/fresh,">",1.05)
        result["P2_switch"] = (p.at("npz",t)/p.at("switch",t),">",2)
    if p.cap in LADDER:
        result["P2_rivals"] = (p.at("generated",t)/p.at("rivals",t),">",1.25)
    if p.cap in JOINT:
        result["P3_joint"] = (p.quote("joint",times=t)*2880/p.cap,">",2)
        result["P3_eight"] = (p.at("eight",t)/p.at("flat8",t),"<",.65)
    return result


def pricing():
    rng = np.random.default_rng(5417000)
    sample = (rng.integers(12,size=(5000,12,1))*3+np.arange(3)).reshape(5000,36)
    paired,summary,conditions,tests,allocation,amort = [],[],[],[],[],[]
    for cap in CAPS:
        p,r = Prices(cap),Prices(cap,"repeat")
        assert all(x.raw.shape[0]==36 for x in (p,r))
        assert not set(p.peers).intersection(r.peers)
        # Resample clean and both perturbations together. Interleave all clocks within W and block.
        boot = np.median(p.by_model[sample],axis=1)
        b,rr = run_tests(p,boot),run_tests(r,r.times)
        for name,(v,sign,th) in run_tests(p,p.times).items():
            lo,hi = np.quantile(b[name][0],[.025,.975])
            rep = rr[name][0]
            ok = min(lo,rep)>th if sign==">" else max(hi,rep)<th
            tests.append([name,cap,v,lo,hi,rep,sign,th,int(ok)])
            print(f"{name:<12} {cap/1e6:7.2f} {v:9.5f} [{lo:.5f}, {hi:.5f}] repeat {rep:.5f} {sign}{th} {int(ok)}")
        del boot
        nominal = blocks(cap/2880)[1]
        for s,series in [(p,"main"),(r,"repeat")]:
            assert np.all(s.raw[...,0]>0)
            assert np.all(s.raw[...,5]%4096==s.core)
            w = s.raw[...,0]
            smt = list(s.peers).index(next(u for u in s.peers if u!=s.core))
            cyc = s.raw[...,1]/w
            ratio = w/s.raw[...,2]
            anchor = s.control[:,:,:,0]/4096
            norm = anchor.mean(2)
            normalized = np.median(np.median(w/norm[:,:,None],axis=1),axis=0)
            q = np.quantile(anchor,[.1,.5,.9])
            ci = np.quantile(cyc[(w>20000)&(cyc>0)],[.1,.5,.9])
            conditions.append([series,cap,s.core,*q,*ci,np.mean(ratio>1.1),s.load[:,smt+1].mean(),
                               s.at("legacy"+str(nominal))/s.at("fresh"+str(nominal)),
                               s.at("prelabel")/nominal,
                               s.at("fresh"+str(nominal))/nominal,s.at("bank"+str(nominal))/nominal])
            for j,name in enumerate(s.names):
                if name.startswith(("bank","fresh","legacy","prelabel")): continue
                us = s.at(name)/1000
                lo,hi = np.quantile(s.raw[:,:,j,0]/1000,[.1,.9])
                meta = s.meta[j]
                f = float(s.quote(name))
                a = float(s.quote(name,"bank"))
                q10,q90 = s.bounds(name)
                b10,b90 = s.bounds(name,"bank")
                fn = s.quote(name,times=normalized)
                paired.append([series,cap,name,us,lo,hi,f,*blocks(f),q10,q90,a,*blocks(a),b10,b90,f*2880/cap,
                               fn,meta[3] or "-",meta[4] if meta[4] and meta[0]!=9 else "-",meta[5] or "-",int(s.sizes[0]<=f<=s.sizes[-1]),
                               int(s.sizes[0]<=a<=s.sizes[-1])])
                if name in ("rivals","joint"):
                    done = s.raw[:,0,j,4]
                    assert (done[:,None]==s.raw[:,:,j,4]).all()
                    paid = s.raw[:,0,j,3]
                    if name=="rivals":
                        assert (paid<=cap).all()
                        allocation.append([series,cap,name,meta[3],np.mean(done),done.min(),
                                           int(np.sum(done<meta[3])),np.mean(paid),np.max(paid)])
        for name in ("switch","rivals","lattice","stagger","family","joint","eight","flat8","shift"):
            if name not in p.names: continue
            f = float(p.quote(name))
            a = float(p.quote(name,"bank"))
            vals = [u.bounds(name) for u in (p,r)]
            alts = [u.bounds(name,"bank") for u in (p,r)]
            summary.append([cap,name,cap//2880,*blocks(f),*blocks(a),blocks(r.quote(name))[1],blocks(r.quote(name,"bank"))[1],
                            blocks(min(z[0] for z in vals))[0],blocks(max(z[1] for z in vals))[1],
                            blocks(min(z[0] for z in alts))[0],blocks(max(z[1] for z in alts))[1],
                            p.at(name)/1000,r.at(name)/1000])
            if name in ("switch","rivals"):
                for layout in ("public","raw"):
                    cold = ("npz" if name=="switch" else "generated") if layout=="public" else "raw"+name
                    delta = p.at(cold)-p.at(name)
                    target = p.at("fresh"+str(nominal))-p.at(name)
                    critical = int(np.ceil(delta/target)) if target>0 else -1
                    for n in (1,4,8,16,64,192,1024):
                        amort.append([cap,name,layout,n,(p.at(name)+delta/n)/1000,
                                      blocks(p.quote(name,"fresh",n,layout))[1],
                                      blocks(p.quote(name,"bank",n,layout))[1],critical,
                                      int(max(1,np.ceil(delta/(.1*p.at(name)))))])
    for name,threshold in zip(("P1_fresh","P1_bank","P2_switch","P2_rivals","P3_joint","P3_eight"),(4,3,3,6,3,3)):
        n = sum(x[-1] for x in tests if x[0]==name)
        print(name,"qualifying",n,"required",threshold,"support",n>=threshold)
    save("tests","endpoint B primary lo95 hi95 repeat sign threshold pass",tests)
    save("matched","B method nominal fresh_floor fresh_grant bank_floor bank_grant repeat_fresh_grant repeat_bank_grant fresh_low fresh_high bank_low bank_high us repeat_us",summary)
    save("prices","phase B method us p10us p90us fresh_est fresh_floor fresh_grant f10 f90 bank_est bank_floor bank_grant b10 b90 fresh_nominal control_adjusted rows static_charge padded_charge fresh_bracket bank_bracket",paired)
    save("conditions","phase B cpu anchor_p10_ns_row anchor_med anchor_p90 tsc10_GHz tsc_med tsc90 wall_thread_gt1.1 sibling_busy old_new prelabel_ns_row fresh_ns_row bank_ns_row",conditions)
    save("reuse","B method layout A us fresh_grant bank_grant models_to_nominal models_within_10pct",amort)
    save("stops","phase B method planned mean_done min_done stopped mean_charge max_charge",allocation)


def challenge():
    checks,rows,work = [],[],[]
    for cap in CAPS:
        p = Prices(cap)
        with read(f"probe{cap}.npz") as z:
            names = list(z["names"])
            t = np.median(z["t"],axis=1)
            med = np.median(t,axis=0)
            for name,arm,n in z["checks"]:
                idx = names.index(name)
                other = names.index(name+"_"+arm)
                q = np.quantile(t[:,other]/t[:,idx],[.1,.9])
                checks.append([cap,name,arm,n,med[idx]/1e3,med[other]/1e3,med[other]/med[idx],*q])
            for i,name in enumerate(names):
                if "_" not in name:
                    # Local approximate repricing via the directly rerun matched baseline.
                    anchor = "joint" if cap in JOINT else "rivals"
                    fresh = names.index(anchor+"_fresh")
                    reference = blocks(p.quote(anchor))[1]
                    rows.append([cap,name,med[i]/1e3,med[i]/med[fresh]*reference,reference])
            if cap in JOINT:
                a = z["stats"]
                work.append([cap,*np.max(a[:,[0,7,8,9]],axis=0),int(np.sum(a[:,2]<cap//9000)),
                             (a[:,2]*9000/cap).min(),a[:,1].mean()/cap,a[:,3].mean()/cap,
                             a[:,4].mean()/cap,(a[:,5]*9000/cap).mean(),a[:,6].mean()/cap,
                             a[:,10].max()/cap,a[:,11].max()/cap])
    save("recheck","B method arm rerun_rows us_estimator us_baseline baseline_over_estimator p10 p90",checks)
    save("challenge","B method us local_fresh_approx anchor_rows",rows)
    save("joint_work","B mixed_charge max_abs_mixed_eight max_abs_eight_flat max_abs_joint64_joint32_same_lines stop_count min_completion mean_paid mean_dense_prefix mean_paid32 mean_completion32 full32mean full64max dense64max",work)


def setup():
    out,first = [],[]
    with read("setup.npz") as z:
        a = z["times"]
        for cap in CAPS:
            for name in np.unique(a[a["cap"]==cap]["name"]):
                ns = a[(a["cap"]==cap)&(a["name"]==name)]["ns"]
                out.append([cap,name,*np.quantile(ns/1e3,[.1,.5,.9])])
        rows = z["first"]
        for k in np.unique(rows[:,0]):
            first.append([k,*np.median(rows[rows[:,0]==k,1:].astype(float)/1e6,axis=0)])
    save("setup","B operation p10us med_us p90us",out)
    save("startup","method import_ms data_ms compile_ms first_incl_compile_ms total_ms subprocess_ms",first)


def strongest():
    out,book,sort = [],[],[]
    for phase in range(2):
        with read(f"sorted{phase}.npz") as z:
            for k,n in enumerate(z["sizes"]):
                med = np.median(z["t"][k],axis=0)
                j = z["pick"][k]
                fee = np.median(z["sort"][k])
                saving = med[0]-med[j]
                sort.append([phase,n,j*4,med[0]/n,med[j]/n,med[0]/med[j],fee/n,
                             int(np.ceil(fee/saving)) if saving>0 else -1,*med[3:]])
    for cap in CAPS:
        observations = {}
        for phase in range(2):
            with read(f"strong{phase}_{cap}.npz") as z:
                for i,name in enumerate(z["names"]):
                    t = np.median(z["t"][i],axis=1)
                    med = np.median(t,axis=0)
                    rows = z["rows"][i]
                    newer = np.isfinite(med[4])
                    target = np.minimum(med[0],med[4]) if newer else med[0]
                    count = med[0]*rows/med[1:4]
                    paired = t[:,0,None]*rows/t[:,1:4]
                    both = target*rows/med[1:4]
                    high = max(both[1:])
                    best = max(count[1:])
                    b10,b90 = np.quantile(paired[:,1:].max(1),[.1,.9])
                    sort_models = -1
                    if count[2]>count[1]:
                        sort_models = int(np.ceil(z["sort"][i]/(med[0]*(count[2]/count[1]-1))))
                    out.append([phase,cap,name,med[0]/1000,*rows,*count,*blocks(best),b10,b90,
                                count[2]/count[1],z["sort"][i]/1e3,sort_models,
                                med[4]/med[0] if newer else "-",z["latsort"][i]/1e3,
                                *blocks(high),*blocks(both[0])])
                    observations.setdefault(name,[]).append((count[0],best,b10,b90,both[0],high))
        for name,pair in observations.items():
            vals = np.array(pair)
            m = np.median(vals,0)
            grant,lo,hi,both,larger = bank_envelope(vals[:,[1,2,3,5]])
            book.append([cap,name,blocks(m[0])[1],grant,lo,hi,blocks(m[4])[1],both,larger])
    save("bank","phase B method us n_fresh n_bank n_ordered f b ordered faster_floor faster_grant p10 p90 speedup sort_us sort_models lattice_ratio lattice_sort_us both_floor both_grant both_fresh_floor both_fresh_grant",out)
    save("strongest","B method fresh_grant bank_grant bank_low bank_high both_fresh both_bank larger_bank_grant",book)
    save("ordering","phase rows tile bank_ns_row ordered_ns_row speedup sort_ns_row models_to_break_even fallback_blocks new_masks",sort)


def more():
    wall,old,batch,stress = [],[],[],[]
    for cap in LADDER:
        with read(f"history{cap}.npz") as z:
            m = np.median(np.median(z["t"],axis=1),axis=0)
            assert np.max(z["checks"])<=1e-6
            old.append([cap,*(m[:7]/1000),m[0]/m[1],m[2]/m[3],m[4]/m[5],
                        m[7]/m[8] if len(m)>7 else "-",z["checks"].max(),
                        *[blocks(m[1]*z[n]/m[j])[1] for n,j in [("n",4),("n",5),("n64",6)]]])
    save("history","B old_us public_us old_first public_first prior32 fresh32 prior64 warm_ratio first_ratio sampler_speedup switch_ratio max_diff prior_grant fresh_grant double_grant",old)
    for cap in [900000,7200000,115200000,2160000,34560000]:
        with read(f"batch{cap}.npz") as z:
            names = z["methods"].tolist()
            for n,t in zip(z["amounts"],z["times"]):
                med = np.median(t,axis=0)/n/1e3
                ref = med[names.index("fresh")]
                for i,name in enumerate(names):
                    a,b = med[i]
                    batch.append([cap,n,name,int(z["n"]),a[1],b[1],b[0]*n,a[3],
                                  a[1]/ref[0,1],b[1]/ref[1,1]])
    save("batch","B models method baseline_rows resident_us first_us setup_us native_us resident_fresh first_fresh",batch)
    for cap in JOINT+[900000,115200000]:
        with read(f"stress{cap}.npz") as z:
            a = z["counts"]
            planned = int(z["planned"])
            done = a[:,0]
            assert a[:,1].max()<=cap
            extras = [np.sum(a[:,2]>cap),a[:,4].max()/cap,(a[:,5]/planned).mean()] if cap in JOINT else ["-"]*3
            stress.append([cap,len(a),int(np.sum(done<planned)),done.min()/planned,
                           np.sum(a[:,3]>cap),a[:,3].max()/cap,*extras,int(z["rows"]),
                           *np.quantile(int(z["rows"])*a[:,6]/a[:,7],[.1,.5,.9])])
    save("stress","B weights stops min_done full_over full_peak completed_dense_over full_dense_peak completion32 iid_retimed p10 median p90",stress)
    for n in [256<<i for i in range(12)]:
        with read(f"fold{n}.npz") as z:
            m = np.median(z["t"],axis=0)
            for i,label in enumerate(["bank","fresh"]):
                q = z["pick"][i]
                wall.append([n,label,q*4,m[i,0]/n,m[i,q]/n,m[i,0]/m[i,q]])
    save("fold","rows arm tile native_ns_row gate_table_ns_row speedup",wall)


if __name__=="__main__":
    pricing()
    challenge()
    if "--partial" not in sys.argv:
        setup()
        strongest()
        more()
