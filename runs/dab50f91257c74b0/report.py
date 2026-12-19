"""Report terminal, age, intervention and failure tests. All ratios divide pooled losses."""
import sys
from time import process_time
import numpy as np

from common import CAPS,GROUPS,ROOT,RANK,GAP,NS,read
from forecast import METHOD,INDEX,rays
from scores import (Panel,ARITH,CONTROLS,boot,ci,confidence,mean,ratio,paired_diff,
                    report,simultaneous,summarize)
from wall_score import latency,table

np.set_printoptions(precision=4,suppress=True,linewidth=160)


def section(name):
    print("\n"+name)


def primary(p):
    section(f"Terminal {GROUPS[p.g][1]} N {p.m} reference {p.n}")
    print("Accuracy min, p10 median p90 max",np.percentile(p.r,[0,10,50,90,100]),
          "mean",p.r.mean(),"SD",p.r.std(),"rms reference se",np.sqrt(np.mean(p.se**2)))
    print("Sparse pilot cost p10 p50 p90",np.percentile(p.units,[10,50,90]),
          "pilot minus full active cost RMS",np.mean((p.units-p.o.active.sum(1)/p.n)**2)**.5)
    print("Empirical dense risk / analytic and stopped sparse / expected",p.id_loss.mean(0)/p.dense.mean(0),
          p.sp_loss.mean(0)/p.sparse.mean(0))
    print("Method, cap M, dense, sparse, paid, paid vs sparse, bias, half product ratio, robust wins/losses.")
    allu=[]
    for method in ARITH:
        valid=RANK if method in ARITH[:2] else GAP
        for b in valid:
            wins,loss=p.wins(b,method)
            print(f"{method:7} {CAPS[b]/1e6:5.1f}",*(p.risk(b,method,met) for met in ("dense","sparse","paid","active")),
                  f"{p.err[:,b,INDEX[method]].mean():+.6f}",
                  f"{p.cross[:,b,INDEX[method]].mean()/p.dense[:,b].mean():.4f}",
                  wins.sum(),loss.sum())
        for met in ("dense","sparse"):
            d=getattr(p,met)[:,valid]
            a=p.loss[:,valid,INDEX[method]]
            x=a.mean(0)/d.mean(0)
            z=(p.boot@a)/(p.boot@d)
            upper=ci(z)[1]
            if np.all(x>0):
                allu.append((x,z))
                print(method,met,"pointwise wins",np.count_nonzero(upper<1),"simultaneous upper",simultaneous(x,z))
    if allu:
        point=np.concatenate([v[0] for v in allu])
        samp=np.concatenate([v[1] for v in allu],1)
        print("Joint simultaneous upper for method × dense/sparse × caps",simultaneous(point,samp))
    print("Dense risk ratios. Active against actual sparse work for point controls, then repriced diagnostics.")
    for name in CONTROLS+("three","frozen","terminal","raw","straight","secant","open","fixed"):
        j=INDEX[name]
        v=p.valid[:,j]
        e=p.loss[:,v,j].mean(0)
        print(name,e/p.dense[:,v].mean(0),"active" if name in CONTROLS else "alternative",e/p.other[:,v,j].mean(0),
              "over",np.sum(p.cost[:,v,j]>CAPS[v],axis=0))
    print("Mean ratios versus dense iid at individually charged work, four small caps.")
    for method in ("plain","gap"):
        a=p.loss[:,:4,INDEX[method]]
        d=p.paid[:,:4,INDEX[method]]
        print(method,report(np.mean(a.mean(0)/d.mean(0)),((p.boot@a)/(p.boot@d)).mean(1)))
    z=lambda name:p.loss[:,:4,INDEX[name]]
    t=lambda name:p.paid[:,:4,INDEX[name]]
    comparison=lambda w,m:((w@z(m))/(w@t(m))).mean(-1)
    diff=lambda w:comparison(w,"plain")-comparison(w,"gap")
    print("mean paid plain - gap",report(diff(np.full(p.m,1/p.m)),diff(p.boot)))
    for b,name in [(6,"plain"),(6,"rank"),(8,"rank"),(8,"stagger"),(8,"lattice"),(8,"denseq"),
                   (3,"three"),(3,"terminal"),(3,"frozen"),(3,"stagger"),(3,"raw")]:
        print("refined /",name,CAPS[b],ratio(p.errors(b,"refined"),p.errors(b,name)))
    print("Full completion, paid repricing and tie-continuation stops")
    for j,name in enumerate(ARITH):
        order=RANK if j<2 else GAP
        original=p.cost[:,order,j]
        if j<2:
            setup=(24000+np.array([110*(CAPS[b]//900000) for b in order])*(650 if j==0 else 360))
            stops=(p.d.counts[:,order,6*j] < p.d.counts[:,order,6*j+1])
        else:
            c=p.d.charges[:,order,j-2]
            setup=2048+c[:,:,10]*850+c[:,:,14]
            stops=c[:,:,3]+c[:,:,4]>0
        print(name,"mean charge/cap",np.mean(original/CAPS[list(order)],0),
              "stops",stops.sum(0),"overruns",np.sum(original>CAPS[list(order)]),
              "over dense",np.sum(p.alt[:,order,j]>CAPS[list(order)],0),
              "over double setup",np.sum(original+setup>CAPS[list(order)],0),
              "ratios at double setup",p.loss[:,order,j].mean(0)/(p.v[:,None]/((original+setup)//2880)).mean(0))


def individual(p):
    section("Individual seeds at .002. Noisy reference certified comparisons use 95% Clopper-Pearson.")
    for name in ARITH:
        valid=RANK if name in ARITH[:2] else GAP
        win=[]; loss=[]; point=[]
        for b in valid:
            w,l=p.wins(b,name)
            win.append(w)
            loss.append(l)
            e=p.errors(b,name)
            point.append(e<p.dense[:,b])
            worst=np.argmax(e/p.dense[:,b])
            share=np.sort(e)[-10:].sum()/e.sum()
            print(name,CAPS[b],"point wins",point[-1].sum(),"resolved w/l",w.sum(),l.sum(),
                  "worst start",2160000+worst,"truth",round(p.r[worst],6),"prediction",round(p.kept(b,name)[worst],6),
                  "loss / iid",round(e[worst]/p.dense[worst,b],2),"share top 10",round(share,4))
        win=np.stack(win)
        loss=np.stack(loss)
        point=np.stack(point)
        flip=win.any(0)&loss.any(0)
        print(name,"point all wins",point.all(0).sum(),"point flip",(point.any(0)&~point.all(0)).sum(),
              "resolved both signs",flip.sum(),"first ten",np.where(flip)[0][:10]+2160000,
              "low win -> high loss",(win[0]&loss[-1]).sum(),"reverse",(loss[0]&win[-1]).sum())
    for b,j in ((3,0),(8,1)):
        z=p.d.layout[:64,j]
        e=(z-p.r[:64,None])**2-p.se[:64,None]**2
        d=p.dense[:64,b].mean()
        print("refined layout check",CAPS[b],"selected",p.errors(b,"refined")[:64].mean()/d,
              "alternates",e.mean(0)/d)
        # Average over distinct pairs of layouts. Subtract the one shared reference variance.
        a=z-p.r[:64,None]
        k=z.shape[1]
        common=(a.sum(1)**2-(a*a).sum(1))/(k*(k-1))-p.se[:64]**2
        variation=z.var(1,ddof=1)
        np.testing.assert_allclose(common+variation,e.mean(1),atol=1e-14)
        print("post hoc cross-layout and layout-dependent risk / iid, conditional on eight layouts",
              *(ratio(v,p.dense[:64,b]) for v in (common,variation)))

    print("Refined versus the strongest observed point control by cap. Simultaneous upper across all 32 comparisons.")
    a=p.loss[:,RANK,INDEX["refined"]]
    controls=np.stack([p.loss[:,RANK,INDEX[name]] for name in CONTROLS],axis=1)
    baseline=controls.mean(0)
    r=a.mean(0)/baseline
    samples=np.stack([(p.boot@a)/(p.boot@u) for u in controls.transpose(1,0,2)],axis=1)
    ub=simultaneous(r.ravel(),samples.reshape(len(p.boot),-1)).reshape(r.shape)
    for j,k in enumerate(baseline.argmin(0)):
        print(CAPS[RANK[j]],CONTROLS[k],report(r[k,j],samples[:,k,j]),"largest joint upper",ub[:,j].max())


def challenge(p):
    section("Age, noise and fixed interventions. 7.2M and 57.6M dense, 230.4M refined.")
    for g,q in p.items():
        print(g,GROUPS[g],"mean",round(q.r.mean(),5),"p10-90",np.percentile(q.r,[10,90]))
        for b in (3,6):
            print(CAPS[b],*(name+" "+q.risk(b,name) for name in (*ARITH,"stagger","lattice")))
        print("refined 230.4M",q.risk(8,"refined"))
    print("Paired .002 changes in 7.2M risk relative to terminal.")
    for g in (4,6,8,10,12):
        a,z=p[g],p[1]
        def value(q,name,w):
            return (w@q.errors(3,name))/(w@q.dense[:,3])
        def shifts(w):
            return np.array([value(a,m,w)-value(z,m,w) for m in ("refined","plain")])
        d=shifts(np.full(z.m,1/z.m))
        v=shifts(z.boot)
        print(GROUPS[g],*(report(x,y) for x,y in zip(d,v)),"plain minus refined",report(d[1]-d[0],v[1]-v[0]))
    print("Paired intervention differences; n=64; |truth|>3 se directions plus MSE ratio.")
    for g,h in [(13,7),(15,7),(13,15),(14,8),(16,8),(14,16),(17,0),(19,0),(17,19),
                (18,1),(20,1),(18,20)]:
        for b in (3,6):
            chunks=[]
            for name in ("refined","plain","stagger","lattice"):
                d,y,clear,loss,risk=paired_diff(p[g],p[h],b,name)
                chunks.append(f"{name} {ratio(loss,risk)} sign {((d*y>0)&clear).sum()}/{clear.sum()}")
            print(g,h,CAPS[b],"rms change",round(np.sqrt(np.mean(d*d)),5),*chunks)


def subsets(p,dry):
    section("Failure and gate family checks. Group by half 0, score only half 1.")
    base=p[0].halves[:,0]
    for g in (0,1,2):
        q=Panel(g,dry,half=1)
        train=q.halves[:,0]
        direction=q.d.pulse[:,1]
        pulse=q.d.pulse[:,2]
        masks={"clean<.90":base<.90,"clean bottom fifth":base<=np.percentile(base,20),
               "copy<.75":train<.75,"copy>=.75":train>=.75,"positive":direction>0,"negative":direction<0,
               "low pulse RMS":pulse<=np.median(pulse),"high pulse RMS":pulse>np.median(pulse)}
        for name,mask in masks.items():
            if not mask.any():
                print(g,name,"empty")
                continue
            print(g,name,mask.sum(),"score mean",round(q.r[mask].mean(),5),
                  *(m+":"+q.risk(3,m,mask=mask) for m in (*ARITH,"stagger")),
                  "230.4M refined",q.risk(8,"refined",mask=mask))


def positions(p):
    section("Rank errors by last leader. Signed contribution / total corrected MSE.")
    for g in (0,1,2,4,6,8,10,12):
        a=p[g]
        assert not np.any(a.o.hist[...,24:])
        h=a.o.hist[...,:24].sum(1)
        miss=(h[:,0]-h[:,1])/a.n
        outside=h[:,2].sum(1)/a.n
        print(g,"mean lower winner mass",outside.mean(),"share mistakes",outside.mean()/(1-a.r.mean()))
        for b,t in ((3,0),(8,1)):
            d=miss-a.d.miss[:,t,0]
            e=a.kept(b,"refined")-a.r
            np.testing.assert_allclose(d.sum(1),e,atol=1e-11)
            m=(d*e[:,None]-miss*a.r[:,None]/(a.n-1)).mean(0)
            np.testing.assert_allclose(m.sum(),a.errors(b,"refined").mean(),atol=1e-11)
            z=m.reshape(8,3)/m.sum()
            print(CAPS[b],"slot 3..10",z.sum(1),"rank 3,2,1",z.sum(0),"last-slot rank split",z[-1])


def mechanism(p):
    section("When an apparently safe winner fails. Frozen 7.2M gap contexts, stratified 32+32.")
    _,_,mx,_,_=rays(7200000)
    for g in (4,6,8,10,12,1,14,16,18,20):
        a=p[g]
        v=a.d.orient
        ref=a.o.conditional/32
        target=ref.mean(1)
        flag=v[:,3]
        slot=mx[None,:]==9
        safe=flag==2
        outer=ref.mean(2)-a.halves
        print("group",g,"safe rate",safe.mean(),"safe missed mass",np.mean(safe*(1-target)),
              "last M share of safe and missed",ratio((safe&slot).sum(1),safe.sum(1)),
              ratio((safe*slot*(1-target)).sum(1),(safe*(1-target)).sum(1)),
              "outer bias",outer.mean(),"outer loss / iid",np.mean(outer.prod(1))/a.dense[:,3].mean())
        for j,name in enumerate(("gap","plain","open")):
            z=v[:,j]
            inner=z[:,None,:]-ref
            delta=inner.mean(2)
            local=np.mean(inner.prod(1),axis=1)
            full=(outer+delta).prod(1)
            std=a.dense[:,3].mean()
            group_bias=np.stack([np.mean((z-target)*(flag==s),axis=1) for s in range(3)],1)
            total=z.mean(1)-a.r
            contribution=(group_bias*total[:,None]).mean(0)/std
            cross=delta[:,0]*outer[:,1]+delta[:,1]*outer[:,0]
            np.testing.assert_allclose(z.mean(1),a.kept(3,name),atol=1e-10)
            print(name,"inner bias",mean(delta.mean(1)),"conditional loss",mean(local),
                  "inner/cross/total / iid",np.array([delta.prod(1).mean(),cross.mean(),full.mean()])/std,
                  "bias by loss/watch/safe",group_bias.mean(0),"risk shares in iid units",contribution)
        stops=a.d.charges[:,3,1,3:5].sum(1)/len(mx)
        print("mean plain stopped share",stops.mean(),"bias from stop",mean((v[:,1]-v[:,2]).mean(1)))


def high(p):
    section("100M terminal .002. 16+16 strata per ray. Order = anchor loss, watch, safe, each split by last M.")
    frozen=read(ROOT/"high.npz")
    z=read(ROOT/"rays.npz")
    q=p[1]
    d=q.dense[:,7].mean()
    a=z["truth"]-q.halves
    size=z["size"]
    print("prevalence",size.sum(0)/size.sum(),"outer bias",mean(a.mean(1)),
          "outer / iid",ratio(a.prod(1),q.dense[:,7]))
    for j,name in enumerate(("gap","plain","open")):
        inner=z["means"][:,j]
        delta=inner.sum(-1)
        np.testing.assert_allclose(delta+z["truth"],np.broadcast_to(frozen["values"][:,j,None],delta.shape),atol=1e-10)
        e=frozen["values"][:,j]-q.r
        print(name,"mean work",frozen["cost"][:,j].mean(),"inner bias",mean(delta.mean(1)),
              "conditional loss",mean(z["second"][:,j].sum(1)),"inner / iid",ratio(delta.prod(1),q.dense[:,7]),
              "total / iid",ratio(e**2-q.se**2,q.dense[:,7]))
        print("bias slices",inner.mean((0,1)),"risk contribution in iid units",(inner.mean(1)*e[:,None]).mean(0)/d)
    print("plain - open bias",mean(frozen["values"][:,1]-frozen["values"][:,2]))


def repeat(p,dry):
    section("Independent uncollapsed rerating .002, 2^23 examples per terminal.")
    q=Panel(1,dry,rerate=True)
    print("Reference disagreement RMS",np.sqrt(np.mean((q.r-p.r)**2)),"expected",
          np.sqrt(np.mean(q.se**2+p.se**2)))
    for m in ARITH:
        print(m,*(q.risk(b,m) for b in (RANK if m in ARITH[:2] else GAP)))
    print("Repeated 230.4M refined / stagger",ratio(q.errors(8,"refined"),q.errors(8,"stagger")))


def robustness(p):
    section("Post hoc. Simultaneous seed-level reversals at .002. One CP interval per seed, Bonferroni over 192.")
    q=p[1]
    ci0=confidence(q.hits,q.n,.05/q.m)
    for method in ARITH:
        valid=RANK if method in ARITH[:2] else GAP
        outcomes=np.array([q.wins(b,method,ci0) for b in valid])
        flip=outcomes[:,0].any(0)&outcomes[:,1].any(0)
        print(method,"resolved wins / losses",outcomes.sum(2).T,"both signs",flip.sum(),
              "first 10",2160000+np.where(flip)[0][:10])
        for i in np.where(flip)[0][:2]:
            print(2160000+i,"p interval",ci0[0][i],ci0[1][i],
                  "wins at",CAPS[list(valid)][outcomes[:,0,i]],"loses at",CAPS[list(valid)][outcomes[:,1,i]])
    print("Post hoc. Residual correlation across paired weights, subtract known reference variance.")
    for method in ARITH:
        for b in [3,6,8 if method in ARITH[:2] else 7]:
            pairs=[]
            for g,h in ((0,1),(1,2),(0,2)):
                a=p[g].kept(b,method)-p[g].r
                c=p[h].kept(b,method)-p[h].r
                def correlation(w):
                    s=w@(a*c)-(w@a)*(w@c)
                    u=w@(a*a)-(w@a)**2-(1-1/q.m)*(w@(p[g].se**2))
                    v=w@(c*c)-(w@c)**2-(1-1/q.m)*(w@(p[h].se**2))
                    return s/np.sqrt(u*v)
                pairs.append(report(correlation(np.full(q.m,1/q.m)),correlation(q.boot)))
            print(method,CAPS[b],"clean-.002, .002-.004, clean-.004",*pairs)
    section("Terminal .002 early exits and repricing sensitivity.")
    for j,m in enumerate(ARITH):
        for b in (RANK if m in ARITH[:2] else GAP):
            if j<2:
                complete=q.d.counts[:,b,j*6]==q.d.counts[:,b,j*6+1]
            else:
                complete=q.d.charges[:,b,j-2,3:5].sum(1)==0
            if not complete.all():
                x=q.errors(b,m)
                print(m,CAPS[b],"affected",sum(~complete),"share loss",x[~complete].sum()/x.sum(),
                      "first 10",2160000+np.where(~complete)[0][:10])
    for b in (3,6,8):
        print("refined",CAPS[b],"vs realized dense and stopped active",q.risk(b,"refined","id_loss"),
              q.risk(b,"refined","sp_loss"))
    print("Relative efficiency under active charges. Refined vs point controls at their own actual active costs.")
    for b in (0,3,6,8):
        for control in CONTROLS:
            e=q.errors(b,"refined")
            f=q.errors(b,control)
            a=q.denom(b,"refined","active")
            z=q.denom(b,control,"other")
            point=(e.mean()/a.mean())/(f.mean()/z.mean())
            v=((q.boot@e)/(q.boot@a))/((q.boot@f)/(q.boot@z))
            print(CAPS[b],control,report(point,v))


def run(dry):
    base=ROOT/".cache" if dry else ROOT
    p={g:Panel(g,dry) for g in range(len(GROUPS))}
    rows=[]
    individuals=[]
    for g,q in p.items():
        for d in summarize(q):
            rows.append(dict(group=g,**d))
        for i in range(q.m):
            r=dict(group=g,seed=2160000+i,model=q.d.model[i],N=q.n,halfA=q.halves[i,0],halfB=q.halves[i,1],
                   accuracy=q.r[i],pulse=q.d.pulse[i,1],pulse_rms=q.d.pulse[i,2],active=q.units[i])
            for name in ARITH+CONTROLS:
                for b in (0,3,6,8):
                    r[name+str(int(CAPS[b]))]=q.kept(b,name)[i]
            individuals.append(r)
    table(base/"metrics.tsv",rows)
    table(base/"seeds.tsv",individuals)
    for g in (1,0,2):
        primary(p[g])
    individual(p[1])
    challenge(p)
    subsets(p,dry)
    if not dry:
        positions(p)
        mechanism(p)
        high(p)
        import attribution, sensitivity, gates, effect, replicate, isa, reuse
        attribution.score()
        gates.score()
        effect.score(p)
        sensitivity.score(p[1])
        replicate.score(p)
        isa.score(p[1])
        reuse.score(p[1])
        robustness(p)
    repeat(p[1],dry)
    if (ROOT/"bracket.npz").exists():
        wall,simple=latency(p[1])
        table(base/"wall.tsv",wall)
        table(base/"time.tsv",simple)


if __name__=="__main__":
    run(sys.argv[1]=="dev")
    print("Report CPU",process_time())
