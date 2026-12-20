"""Read committed arrays. Lower relative MSE and time × MSE are better."""
import csv
import sys

import numpy as np
from measure import DIR, CAPS, med, ceil16, invert, quote, METHODS as TIMERS
from study import D, N, NAMES, SCALES, METHODS, MATCH

M=len(TIMERS)
R=20000
A=(1,2,4,8,16,32,64,128,192,256,512,1024,np.inf)


def write(name,columns,rows):
    with open(DIR/name,'w',newline='') as f:
        out=csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow(columns.split())
        for row in rows:
            assert len(row)==len(columns.split()),(name,row)
            out.writerow([f'{x:.10g}' if isinstance(x,(float,np.floating)) else x for x in row])


def band(value,draws):
    sd=draws.std(0,ddof=1)
    critical=np.quantile(np.abs((draws-value)/sd).reshape(len(draws),-1).max(1),.95)
    return np.stack((value,value-critical*sd,value+critical*sd),-1),critical


def generated(target,z,work,models,cost):
    # Setup once on both sides. Fresh includes its own RNG and labels.
    n=z['sizes']
    gen=np.median(z['setup'],1)
    time=work[M:].reshape(-1,3)
    extra=np.column_stack([np.zeros(len(n)),gen[:,0],gen.sum(1)])
    x=target+cost/models
    rows=np.array([invert(x,t,n) for t in (time+extra/models).T])
    return ceil16(rows),np.count_nonzero((rows<n[0])|(rows>n[-1]))


def timing():
    prices=[]
    reuse=[]
    per=[]
    curves=[]
    clips=[]
    bootgen=np.random.default_rng(5466000)
    for phase in range(2):
        tab=[]
        drawidx=(3*bootgen.integers(0,6,(5000,6,1))+np.arange(3)).reshape(-1,18)
        for j,cap in enumerate(CAPS):
            with np.load(DIR/f'clock{phase}_{j}.npz') as f: z=dict(f)
            sizes,t,build=z['sizes'],z['t'],z['build']
            assert tuple(z['methods'])==TIMERS
            times=med(t[...,0])
            grants=ceil16(quote(times,sizes))
            np.testing.assert_array_equal(grants,z['grant'])
            ht,pt,qt,lat,old,early,late,prefix,layers,erfc=times[:M]
            counts=grants[0]
            perW=np.median(t[...,0],1)
            w_rows=np.array([quote(v,sizes)[0] for v in perW])
            loads=np.median(build[:,13:17],axis=0)
            gen=np.array([np.median(build[:,a:a+2].sum(1)) for a in (0,4,8)]+[np.median(build[:,12])])
            for n in A:
                for i in range(2):
                    setup=(gen,loads)[i]
                    ns=times[:4]+setup/n
                    rows,bad=generated(ht,z,times,n,setup[0])
                    if bad: clips.append((phase,cap,n,i,bad))
                    reuse.append([phase,cap,'generated' if i==0 else 'raw',n,*(ns/1e3),*rows,bad])
            setup=np.median(z['setup'],1)
            for nr,vals,cost in zip(sizes,times[M:].reshape(-1,3),setup):
                curves.append([phase,cap,nr,*(vals/1e3),*(cost/1e3)])
            rerate=med(z['match'])
            ratio=rerate[:,1:]/rerate[:,:1]
            cpu_overrun=np.mean(t[...,1]>1.1*t[...,2])
            cpu_t=med(t[...,2])
            matched_cpu=ceil16(quote(cpu_t,sizes))[0]
            # Resample weight clusters, retaining all 3 versions and the clock pairs.
            bt=np.concatenate([np.median(perW[ids],axis=1) for ids in np.array_split(drawidx,20)])
            bgrids=np.median(build[bootgen.integers(0,len(build),(len(bt),len(build))),3],axis=1)
            bclocks=bt[:,M:].reshape(len(bt),-1,3)
            sampled=ceil16(invert(bt[:,0],bclocks[:,:,0],sizes))/(cap/2880)
            draws=np.stack((bt[:,4]/bt[:,0],sampled,bt[:,6]/bt[:,0],bgrids/bt[:,0]),1)
            est=np.array([old/ht,counts[0]/(cap/2880),late/ht,np.median(build[:,3])/ht])
            ci=np.stack([est,*np.quantile(draws,[.025,.975],axis=0)],axis=1)
            sens=np.quantile(w_rows,[.1,.9],axis=0)
            prices.append([phase,cap,int(z['core']),*(times[:M]/1e3),*grants.flatten(),*ratio.ravel(),
                           *matched_cpu,*sens.ravel(),*ci.ravel(),cpu_overrun,*(gen/1e3),*(loads/1e3),*z['lengths']])
            tab.append(dict(t=times[:M],grants=grants,sens=sens,match=ratio,ci=ci,cpu=matched_cpu))
            print(phase,'cpu',int(z['core']),cap,'H P Pt lattice FP64 E L prefix layers erfc us',
                  np.round(times[:M]/1e3,2))
            print(' granted H fresh plain sorted',counts,'P',grants[1],'clock ratio at H grants',
                  ratio[0].round(3),'wall/thread over 1.1',round(cpu_overrun,4))
            print(' H64/H, n/nominal, late/H, full/H [pt,lo,hi]',ci.round(4).tolist())
            print(' H grid, pack, query, full, load us',np.round(np.median(build,0)[[0,1,2,3,13]]/1e3,2))
        per.append({key:np.stack([x[key] for x in tab]) for key in tab[0]})
    def fields(names,kinds):
        return ' '.join(a+'_'+b for a in names.split() for b in kinds.split())
    head='phase cap cpu '+' '.join(t+'_us' for t in TIMERS)
    head+=' '+fields('H P Pt QMC','fresh plain sorted')+' '+fields('checkH checkP checkPt checkQMC','fresh plain sorted')
    head+=' '+fields('thread p10 p90','fresh plain sorted')+' '+fields('speedup freshNominal lateFrac fullRatio','pt lo hi')
    head+=' preempt '+fields('build_us load_us bytes','H P Pt QMC')
    write('prices.tsv',head,prices)
    write('reuse.tsv','phase cap setup models H_us P_us Pt_us QMC_us fresh plain sorted outside',reuse)
    write('curves.tsv','phase cap rows fresh_us plain_us sorted_us generation_us ordering_us',curves)
    print('out-of-range setup inversions',clips)
    return per,reuse


def precision(z):
    est=z['est']
    a=z['stats']
    r=z['original']
    drift=np.abs(est[...,:2]-est[...,4:6])
    for i,name in enumerate(('H','P')):
        e=drift[...,i]
        print(name,"FP32 vs FP64",e.size,'median RMS p99 p999 max',np.median(e),
              np.sqrt(np.mean(e**2)),np.quantile(e,[.99,.999]),e.max(),
              'worst i f j s',np.array(np.unravel_index(e.argmax(),e.shape)))
    stop=a[...,2]!=r[...,2]
    print('stopping mismatches hybrid any',np.sum(stop[...,:2].any(-1)),'of',stop[...,0].size,
          'by E L P',stop.sum(axis=(0,1,2,3)))
    work=[]
    for j,cap in enumerate(CAPS):
        for m,name in enumerate(('early','late','P','H')):
            s=a[:,:,j]
            y=r[:,:,j]
            if m<3:
                v=s[...,m,:]
                q=y[...,m,:]
                stopped=v[...,2]<v[...,4]
                changed=v[...,2]!=q[...,2]
            else:
                v=s[...,:2,:].sum(-2)
                q=y[...,:2,:].sum(-2)
                stopped=v[...,2]<v[...,4]
                changed=stop[:,:,j,:,:2].any(-1)
            work.append([cap,name,*np.mean(v[...,[4,6,5,2,1,3,7,8,9,10,12,13,14]],axis=(0,1,2)),
                         np.mean(stopped),np.sum(changed),np.mean(v[...,3]==q[...,3]),
                         np.mean(v[...,1]==q[...,1]),np.max(abs(v[...,3]-q[...,3])),
                         np.mean(v[...,8]/cap),np.mean(v[...,8]>cap)])
            if m>=2:
                print(cap,name,"fraction stopped",round(stopped.mean(),4),"stop changes",changed.sum(),
                      "exact spent",round(np.mean(v[...,3]==q[...,3]),4),
                      "SIMD work/cap",round(np.mean(v[...,8]/cap),4),"pad/cap",round(np.mean(v[...,9]/cap),4))
    write("work.tsv","cap part rows nodes setup done paid spent fullActive fullSIMD pad denseDone roots pieces arcs stopped stopChanges identicalSpent identicalPaid maxSpendDelta SIMD_over_cap SIMD_overruns",work)
    assert np.all(a[...,:2,1].sum(-1)<=CAPS[:,None])
    assert np.all(a[...,2,1]<=CAPS[:,None])


def estimates(risk,vr,prices):
    n=prices['grants'][:,0]
    t=prices['t']
    a=risk[...,0]
    fresh=a/vr*n[:,0,None]
    bank=a/vr*n[:,1:].max(1)[:,None]
    prod=a/risk[...,1]*(t[:,0]/t[:,1])[:,None]
    return np.stack([fresh,bank,prod],-1)


def score(z,hits,clocks,reuse):
    a=z['est']
    p=hits.sum(-1)/N
    vr=p*(1-p)*N/(N-1)
    p=p[:,None,None,:,None]
    v=vr[:,None,None,:,None]
    err=a-p
    loss=err**2-v/N
    u,w=np.moveaxis(hits/(N//2),-1,0)
    cross=(a-u[:,None,None,:,None])*(a-w[:,None,None,:,None])
    print("N",N,"models",p.size,"methods",METHODS)
    print("max half-cross correction change in nominal units",np.max(abs((cross-loss).mean(0))/
                   vr.mean(0)[None,None,:,None]*(CAPS//2880)[:,None,None]))
    risk=loss.mean(0)
    noise=vr.mean(0)
    nom=(CAPS//2880)[:,None,None]
    nominal=risk*nom/noise[:,None]
    print("nominal fixed and fresh",nominal.mean((1,2)).round(6))
    print("signed errors ×1000",np.round(1000*err.mean((0,2,3)),6))
    base=[]
    for b,name in enumerate(NAMES):
        ix=slice(b*D,(b+1)*D)
        level=loss[ix].mean(0)*nom/vr[ix].mean(0)[:,None]
        for f in range(2):
            for j,cap in enumerate(CAPS):
                for s,sigma in enumerate(SCALES):
                    base.append([name,f,cap,sigma,*level[f,j,s],*err[ix,f,j,s,:2].mean(0)])
    write('bases.tsv','model fresh cap sigma '+' '.join(METHODS)+' bias_H bias_P',base)
    # Every draw keeps its two scales, both layouts, all caps and controls.
    key=np.column_stack([loss.reshape(len(loss),-1),vr])
    g=np.random.default_rng(5466001)
    def draw():
        w=g.multinomial(D,np.full(D,1./D),size=(500,len(NAMES)))
        return w.reshape(len(w),-1).astype(float)@key/len(loss)
    boot=np.concatenate([draw() for _ in range(R//500)])
    br=boot[:,:-2].reshape(R,*risk.shape)
    bv=boot[:,None,None,-2:]
    stats=[]
    cells=[]
    for phase,c in enumerate(clocks):
        mt=c['t']
        pt=estimates(risk,noise,c)
        bs=estimates(br,bv,c)
        for f in (1,0):
            value=pt[f].mean((0,1))
            aux,crit=band(value,bs[:,f].mean((1,2)))
            print('phase',phase,'layout',f,'P3 fresh-bank-H/P joint95%, critical',round(crit,4),aux.round(5).tolist())
            for m,name in enumerate(('fresh','bank','H/P')):
                stats.append([phase,f,name,*aux[m],crit])
            cell,critical=band(pt[f],bs[:,f])
            print('cellwise simultaneous critical',round(critical,5),
                  'upper<1',np.sum(cell[:,:,0,2]<1),np.sum(cell[:,:,1,2]<1))
            ratios=np.stack([risk[f,...,0]/risk[f,...,i] for i in (1,2,3)],-1)
            print("H/P, H/P-time, H/lattice mean MSE ratios",ratios.mean((0,1)).round(5),
                  "Pt/H times",np.round(mt[:,2]/mt[:,0],4))
            rr=br[:,f,...,0]/br[:,f,...,2]
            pp,crit2=band(ratios[...,1],rr)
            print("direct H/P-time lower>1",np.sum(pp[...,1]>1),
                  "joint lower",np.round(pp[...,1],3).tolist(),"critical",round(crit2,4))
            bound=c['sens']
            strength=np.stack([bound[:,0,0],bound[:,1,0],bound[:,0,1:].max(1),bound[:,1,1:].max(1),
                               c['cpu'][:,0],c['cpu'][:,1:].max(1)],-1)
            print("fresh,bank p10/p90, thread grants risk",np.round(
                ((risk[f,...,0]/noise)[...,None]*strength[:,None,:]).mean((0,1)),5))
            for j,cap in enumerate(CAPS):
                for s,sigma in enumerate(SCALES):
                    cells.append([phase,f,cap,sigma,*nominal[f,j,s],*cell[j,s].ravel(),*pp[j,s],
                                  ratios[j,s,2],risk[f,j,s,1]/noise[s]*c['grants'][j,1,0],
                                  risk[f,j,s,1]/noise[s]*c['grants'][j,1,1:].max(),
                                  *err[:,f,j,s,:2].mean(0)])
    write('risk.tsv','phase fresh cap sigma '+' '.join(METHODS)+' fresh_H lo_f hi_f bank_H lo_b hi_b HP_product lo_prod hi_prod H_over_Pt lo_pt hi_pt H_over_lattice fresh_P bank_P bias_H bias_P',cells)
    write('primary.tsv','phase fresh target ratio lo hi critical',stats)
    setups=[]
    for phase,cap,setup,k,th,tp,tpt,tq,nf,nb,no,out in reuse:
        j=list(CAPS).index(cap)
        for f in (1,0):
            norm=(risk[f,j,:,0]/noise).mean()
            hp=(risk[f,j,:,0]/risk[f,j,:,1]).mean()*th/tp
            setups.append([phase,cap,setup,k,f,norm*nf,norm*max(nb,no),hp,out])
    write('amortized.tsv','phase cap setup models fresh H_vs_fresh H_vs_bank HP_product outside',setups)
    for phase in range(2):
        for setup in ('generated','raw'):
            for f in (1,0):
                matches=[x for x in setups if x[0]==phase and x[2]==setup and x[4]==f]
                values=np.array([x[5:8] for x in matches]).reshape(4,len(A),3)
                print('phase',phase,setup,'layout',f,'mean H/fresh,H/bank,H/P at A=1,8,32,192,inf',
                      values.mean(0)[[0,3,5,8,-1]].round(4).tolist())
                print("first tested reuse with mean below 1",
                      [next((n for v,n in zip(col,A) if v<1),None) for col in values.mean(0).T])


if __name__=='__main__':
    np.set_printoptions(precision=6,suppress=False)
    if 'timing' in sys.argv:
        timing()
    else:
        with np.load(DIR/'forecast.npz') as loaded: z=dict(loaded)
        precision(z)
        if 'precision' not in sys.argv:
            clocks,reuse=timing()
            with np.load(DIR/'truth.npz') as data: hits=data['hits']
            score(z,hits,clocks,reuse)
