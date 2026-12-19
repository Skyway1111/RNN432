"""Frozen model, placement, timing and intervention comparisons."""
from collections import defaultdict
import csv
from functools import cache
from pathlib import Path
import sys
import numpy as np
from scipy.stats import beta

from common import CAPS, NSTART, OUT, STREAM, load
from compare_time import EXTERNAL, SIMD
from conditional import METHODS, PANELS, PARTS
from forecast import MAIN, VARIANTS
from line import COUNTERS, MULT
from policy import WATCH
from timing import ARM, rows

DEV='dev' in sys.argv
COUNT=8 if DEV else NSTART
REPS=1000 if DEV else 10000
BOOT=STREAM(2340900 if DEV else 2357000).multinomial(COUNT,np.full(COUNT,1./COUNT),size=REPS)/COUNT
ALT=STREAM(2340901 if DEV else 2357001)
SCALE=('clean','.002','.004')
TABLES=defaultdict(list)
SERIES={}
FAMILY={}


def limits(a):
    return np.quantile(a,[.025,.975],axis=0)


def fmt(x):
    return f'{x:.4g}'


def write(name,columns,*data):
    rows=TABLES[name]
    if not rows:
        rows.append(columns.split())
    assert len(rows[0])==len(data),(name,len(rows[0]),len(data))
    rows.append(data)


def save():
    for name,table in TABLES.items():
        with (OUT/(name+'.tsv')).open('w',newline='') as handle:
            f=csv.writer(handle,delimiter='\t',lineterminator='\n')
            f.writerows(table)


def ratio(a,b=1.,boot=BOOT):
    a=np.asarray(a,float)
    b=np.broadcast_to(np.asarray(b,float),a.shape)
    with np.errstate(invalid='ignore',divide='ignore'):
        return a.mean(0)/b.mean(0),(boot@a)/(boot@b)


def metric(s,name,key,a,b=1.,sim=False):
    assert a.shape==(COUNT,9),(s,name,key,a.shape)
    est,dist=ratio(a,b)
    lo,hi=limits(dist)
    row=np.column_stack([est,lo,hi])
    SERIES[s,name,key]=row
    if sim:
        FAMILY[s,name,key]=(est,dist)
    for k,vals in enumerate(row):
        write('risk','sigma estimator comparison cap value lo hi',s,name,key,int(CAPS[k]),*vals)
    return row


def simultaneous():
    # One maximum across both noises, all nine caps, both estimators and five comparators.
    maximum=np.zeros(REPS)
    for est,v in FAMILY.values():
        maximum=np.maximum(maximum,np.max(np.abs(v-est)/np.maximum(v.std(0),1e-15),axis=1))
    q=np.quantile(maximum,.95)
    print('Joint 95% max standardized bootstrap deviation',fmt(q),'over',9*len(FAMILY),'comparisons')
    for (s,m,j),(e,v) in FAMILY.items():
        half=q*v.std(0)
        for k in range(9):
            write('joint','sigma method comparison cap mean lo hi',s,m,j,int(CAPS[k]),e[k],e[k]-half[k],e[k]+half[k])
        if j in ('dense','warm64','flow'):
            print('simultaneous upper',s,m,j,np.round(e+half,3))


def show(s,m,j):
    z=SERIES[s,m,j]
    print(s,m,j,' '.join(f'{a:.3f}[{b:.3f},{c:.3f}]' for a,b,c in z))


@cache
def get(prefix,g):
    return load(OUT/f'{prefix}{1 if DEV else g}.npz')


def stack(groups,prefix,key):
    return np.stack([get(prefix,g)[key] for g in groups],axis=1)


def model_scores(s,groups):
    pred=stack(groups,'pred','pred')
    h=stack(groups,'obs','hit')
    n=int(get('obs',groups[0])['n'])
    r=h.sum(2)/n
    v=r*(1-r)*n/(n-1)
    x=pred[...,0]
    charge=pred[...,1]
    act=pred[...,2]
    err=x-r[:,:,None,None]
    loss=err**2-v[:,:,None,None]/n
    risk=loss.mean(1)
    V=v[:,:,None]
    dense=V/(CAPS//2880)
    unit=stack(groups,'obs','pilot')[:,:,None]
    active=V/((CAPS-272)//unit)
    cuts=stack(groups,'time','matched')
    clocks=stack(groups,'obs','clock')
    draw=stack(groups,'obs','sample')
    emp=(draw[...,0]/(CAPS//2880)-r[:,:,None,None])**2-V[:,:,None]/n
    stopped=(draw[...,1]/draw[...,2]-r[:,:,None,None])**2-V[:,:,None]/n
    q=V/n
    print('\nGroup',s,'directions',len(groups),'R',n,'reference mean, sd',r.mean(),r.std(),
          'active work mean',unit.mean(),'failed starts included',len(r))
    for j,name in enumerate(MAIN):
        a=risk[:,:,j]
        key=name in ('line','flow')
        metric(s,name,'bias',err[...,j].mean(1))
        metric(s,name,'mse',a)
        metric(s,name,'dense',a,dense.mean(1),sim=key and s!='clean')
        metric(s,name,'active',a,active.mean(1),sim=key and s!='clean')
        metric(s,name,'paid',a,(V/(charge[...,j]//2880)).mean(1))
        metric(s,name,'collapsed',a,(V/((CAPS-272)//2368)).mean(1))
        metric(s,name,'uncorrected',a+q.mean(1),dense.mean(1))
        pair=(x[...,j]-2*h[:,:,0,None]/n)*(x[...,j]-2*h[:,:,1,None]/n)
        metric(s,name,'product',pair.mean(1),dense.mean(1))
        metric(s,name,'repriced',a,(V/((act[...,j]-272)//unit)).mean(1))
        if name!='line':
            metric(s,'line',name if name!='dense' else 'denser_lattice',risk[:,:,0],a,sim=(name=='flow' and s!='clean'))
        if len(groups)>1:
            e=err[...,j]
            moment=(e.sum(1)**2-(e*e).sum(1))/(len(groups)*(len(groups)-1))
            metric(s,name,'start_square',moment,dense.mean(1))
            metric(s,name,'start_share',moment,a)
        if key:
            metric(s,name,'iid_empirical',a,emp.mean((1,2)))
            metric(s,name,'active_stop',a,stopped.mean((1,2)))
            metric(s,name,'padding',a,(V/((charge[...,j]+850*match_faces(j))//2880)).mean(1))
            for cold in (0,1):
                for prec in (0,1):
                    rate=cuts[:,:,:,j+2*cold,prec]
                    kind=('cold' if cold else 'warm')+('32' if prec else '64')
                    metric(s,name,kind,a,(V/rate).mean(1),sim=s!='clean' and kind!='cold32')
                    if not cold:
                        z=clocks[...,j,prec]
                        emp_risk=(z/rate-r[:,:,None])**2-q
                        metric(s,name,'simd_emp'+kind[-2:],a,emp_risk.mean(1))
                        metric(s,name,'emp_over_formula'+kind[-2:],emp_risk.mean(1),(V/rate).mean(1))
        for k,B in enumerate(CAPS):
            work=charge[:,:,k,j]
            alt=act[:,:,k,j]
            write('work','sigma method cap mean min max over alternative alt_over',
                  s,name,int(B),work.mean(),work.min(),work.max(),int((work>B).sum()),alt.mean(),int((alt>B).sum()))
    metric(s,'iid','empirical',emp.mean((1,2)),dense.mean(1))
    metric(s,'iid','empirical_active',stopped.mean((1,2)),active.mean(1))
    metric(s,'iid','reference_noise',np.broadcast_to(q.mean(1),dense.mean(1).shape),dense.mean(1))
    if not DEV:
        billed(groups)
    for j,name in enumerate(('line','flow')):
        split(s,name,r,v,n,x[...,j],cuts[...,j,0],groups)
    for j,key in [(0,'line'),(1,'flow'),(2,'refined')]:
        for kind in ('dense','active')+ (('warm64','warm32','cold64','cold32') if j<2 else ()):
            show(s,key,kind)
    for kind in ('flow','refined','strata','bias'):
        show(s,'line',kind)
    if len(groups)>1:
        for name in ('line','flow'):
            show(s,name,'start_share')
    print('published lattice, denser lattice, Sobol')
    for name in ('lattice','dense','sobol'):
        show(s,name,'dense')
    print('Reference check, max |half product - variance corrected| in iid units',
          max(abs(SERIES[s,m,'product'][:,0]-SERIES[s,m,'dense'][:,0]).max() for m in MAIN))
    if s!='clean':
        quick=single(groups[0],s)
        return quick


def match_faces(j):
    if j==0:
        return np.array(MULT)*45
    return 90*(1<<np.arange(9))


def billed(groups):
    for g in groups:
        z=get('pred',g)
        c=z['line'].astype(np.int64)
        w=2048+850*match_faces(0)+2798*c[...,1]+528*(c[...,4]+c[...,5])+288*c[...,7]+16*c[...,9]
        np.testing.assert_array_equal(w,c[...,0])
        c0=z['flow'].astype(np.int64)
        w=2048+850*match_faces(1)+2766*(c0[...,3]+c0[...,4])+464*c0[...,5:8].sum(2)+288*c0[...,8]
        np.testing.assert_array_equal(w,c0[...,0])
        assert (z['pred'][:,:,:-2,1]<=CAPS[:,None]).all()
        assert (z['pred'][:,:,0,2]<=c[...,0]).all()
        assert (z['pred'][:,:,1,2]<=c0[...,0]).all()
        for k in range(9):
            for name,count in [('line',c[:,k]),('flow',c0[:,k]),('refined',z['rank'][:,k])]:
                used=count[:,1] if name=='line' else count[:,3]+count[:,4] if name=='flow' else count[:,0]
                planned=match_faces(0)[k] if name=='line' else match_faces(1)[k] if name=='flow' else count[:,1]
                write('stopping','group method cap mean_planned mean_used stopped worst_fraction',
                      g,name,int(CAPS[k]),np.mean(planned),used.mean(),int((used<planned).sum()),np.min(used/planned))
    c=stack(groups,'pred','line')
    print('line mean spend',np.round(c[...,0].mean((0,1))/CAPS,3),
          'stopped',np.sum(c[...,1]<match_faces(0),(0,1)))
    print('mean split / skipped / saved layers per model at high',c[:,:,8,[5,6,8]].mean((0,1)))


def split(s,name,r,v,n,x,matched,groups):
    delta=.025/(len(r)*9)
    successes=np.rint(n*r).astype(int)
    lo=beta.ppf(delta,successes,n-successes+1)
    hi=beta.ppf(1-delta,successes+1,n-successes)
    vlo=np.minimum(lo*(1-lo),hi*(1-hi))
    vhi=np.where((lo<=.5)&(hi>=.5),.25,np.maximum(lo*(1-lo),hi*(1-hi)))
    err=x-r[:,:,None]
    a=(err**2-v[:,:,None]/n).mean(1)
    lower=np.maximum(0,np.maximum(x-hi[:,:,None],lo[:,:,None]-x))**2
    upper=np.maximum((x-lo[:,:,None])**2,(x-hi[:,:,None])**2)
    for key,count in [('dense',CAPS//2880),('warm64',matched)]:
        est=a/(v[:,:,None]/count).mean(1)
        low=lower.mean(1)/(vhi[:,:,None]/count).mean(1)
        high=upper.mean(1)/(vlo[:,:,None]/count).mean(1)
        print('resolved',s,name,key,'wins/losses by start', (high<1).sum(0),(low>1).sum(0))
        for i in range(len(r)):
            for k in range(9):
                write('starts','sigma method price start cap mean_accuracy bias ratio reference_lo reference_hi',
                      s,name,key,2160000+i,int(CAPS[k]),r[i].mean(),err[i,:,k].mean(),est[i,k],low[i,k],high[i,k])
        if s!='clean':
            clean=get('obs',0)
            weak=clean['hit'].sum(1)/int(clean['n'])<.9
            for label,take in [('weak',weak),('other',~weak)]:
                if take.sum()<2:
                    continue
                wt=np.broadcast_to(take[:,None],a.shape)
                metric(s,name,key+'_'+label,a*wt,(v[:,:,None]/count).mean(1)*wt)


def single(g,s):
    a=get('pred',g)
    o=get('obs',g)
    n=int(o['n'])
    r=o['hit'].sum(1)/n
    v=r*(1-r)*n/(n-1)
    d=v[:,None]/(CAPS//2880)
    val=a['extra'][...,0]
    work=a['extra'][...,1]
    loss=(val-r[:,None,None])**2-v[:,None,None]/n
    base=(a['pred'][:,:,0,0]-r[:,None])**2-v[:,None]/n
    old=(a['pred'][:,:,1,0]-r[:,None])**2-v[:,None]/n
    for j,key in enumerate(VARIANTS):
        p,boot=ratio(loss[:,:,j],d)
        lo,hi=limits(boot)
        paid,_=ratio(loss[:,:,j],v[:,None]/(work[:,:,j]//2880))
        rel,_=ratio(loss[:,:,j],loss[:,:,0])
        for k in range(9):
            write('variants','sigma version cap mse_dense lo hi paid vs_open spend overruns bias',
                  s,key,int(CAPS[k]),p[k],lo[k],hi[k],paid[k],rel[k],work[:,k,j].mean()/CAPS[k],
                  int((work[:,k,j]>CAPS[k]).sum()),(val[:,k,j]-r).mean())
    for j,key in enumerate(('line','flow')):
        q=(base,old)[j]
        metric(s,key,'first',q,d)
        h=get('rep',g)
        nr=int(h['n'])
        rr=h['hit'].sum(1)/nr
        vr=rr*(1-rr)*nr/(nr-1)
        rep=(a['pred'][:,:,j,0]-rr[:,None])**2-vr[:,None]/nr
        metric(s,key,'rerated',rep,vr[:,None]/(CAPS//2880))
        show(s,key,'first')
        show(s,key,'rerated')
        measured=get('time',g)['matched']
        recheck=get('checktime',g)
        for f in (0,1):
            w=measured[:,:,j,f]
            rerun=recheck['matched'][:,:,j,f]
            high=np.maximum(w,rerun)
            metric(s,key,'larger'+str(64>>f),q,v[:,None]/high)
            tm=recheck['times']
            bank=np.minimum(recheck['price'][...,f],320000)
            better=np.maximum(16,16*np.ceil(np.median(tm[...,j]*bank/tm[...,6+f],2)/16))
            metric(s,key,'cached'+str(64>>f),q,v[:,None]/better)
    lay=(a['layouts'][...,0]-r[:,None,None])**2-v[:,None,None]/n
    l=lay.mean(0)/d.mean(0)[:,None]
    for j in range(l.shape[1]):
        for k in range(9):
            write('layouts','sigma layout cap dense',s,2352200+j,int(CAPS[k]),l[k,j])
    metric(s,'line','layout_gain',base,lay.mean(2))
    print('unselected layout min, mean, max',s,np.round(l.min(1),3),np.round(l.mean(1),3),np.round(l.max(1),3))
    for key in ('layout_gain','larger64','larger32','cached64'):
        show(s,'line',key)
    print('same-context MSE in nominal iid units, high cap')
    for key in (*VARIANTS,):
        j=VARIANTS.index(key)
        print(key,fmt(loss[:,-1,j].mean()/d[:,-1].mean()),'mean spend',fmt(work[:,-1,j].mean()/CAPS[-1]))
    return base


def mechanisms(g,s):
    cond=get('cond',g)
    stats=cond['policy']
    r=get('obs',g)
    N=int(r['n'])
    p=r['hit'].sum(1)/N
    v=p*(1-p)*N/(N-1)
    predicted=get('pred',g)['pred']
    e=predicted[:,3,1,0]-p
    base=e*e-v/N
    print('\nPolicy check',s,'#1750 7.2M matched added suffix costs')
    assert (stats[:,1:-1,1]==stats[:,1:2,1]).all()
    for j,name in enumerate(WATCH):
        y=stats[:,j]
        post=(e-y[:,4])**2-v/N
        mid=(e+y[:,10])**2-v/N
        avg=y.mean(0)
        if name!='none':
            print(name,'selected, eligible missed %, T %, signed correction, MSE factors late/early',
                  fmt(avg[0]),fmt(avg[2]/stats[:,0,2].mean()),fmt(avg[3]/avg[2]),fmt(-avg[4]),
                  fmt(post.mean()/base.mean()),fmt(mid.mean()/base.mean()))
        for label,a,b in [('mass',y[:,2],1),('T_mass',y[:,3],1),('T_fraction',y[:,3],y[:,2]),
                          ('coverage',y[:,2],stats[:,0,2]),('any_failure_count',y[:,7],1),
                          ('late_change',-y[:,4],1),('early_change',y[:,10],1),
                          ('late_mse',post,base),('early_mse',mid,base),
                          ('loss_reduction',y[:,6],y[:,5]),('unconfirmed_mass',y[:,8],1),
                          ('falling',y[:,9],1),('count',y[:,0],1),('suffix_charge',y[:,1],1),
                          *[('vs_'+WATCH[b],y[:,2],stats[:,b,2]) for b in (1,2,3,4,5)]]:
            if name=='none' and label in ('T_fraction','loss_reduction'):
                continue
            val,dist=ratio(a,b)
            write('rechecks','sigma policy quantity value lo hi',s,name,label,val,*limits(dist))
            if name in ('T','any') and label in ('vs_uniform','vs_last','vs_lead'):
                print(name,label,np.round([val,*limits(dist)],3))
    for j,(k,parent) in enumerate(PANELS):
        a={key.split('_',1)[1]:z for key,z in cond.items() if key.startswith(str(j)+'_')}
        n=len(a['pred'])
        wt=BOOT if n==COUNT else ALT.multinomial(n,np.full(n,1./n),size=REPS)/n
        grid='parent' if parent else 'proposed'
        print('Conditional',s,CAPS[k],grid,'n',n)
        gap=[]
        for original in (0,1):
            prefix='flow' if original else 'line'
            pre=a['pred'][:,-1 if original else 0]
            outer=a['outer'+str(original)]
            err=pre[:,None]-outer
            terms=a['parts'+str(original)]
            np.testing.assert_allclose(err,terms.sum(2),atol=1e-12,rtol=0)
            x=outer-p[:n,None]
            V=v[:n]/N
            inside=err.prod(1)
            outside=x.prod(1)-V
            cross=(err*x[:,::-1]).sum(1)
            total=(pre-p[:n])**2-V
            np.testing.assert_allclose(total,inside+outside+cross,atol=1e-12,rtol=0)
            risk=v[:n]/(CAPS[k]//2880)
            gap.append(inside)
            t=a['winners'+str(original)].mean(1)
            print(prefix,'pre, tie, checked, rescue mean contributions x1000',
                  np.round(terms.mean((0,1))*1000,4),
                  'inner, outer, cross, total / iid',np.round([f.mean()/risk.mean() for f in (inside,outside,cross,total)],4))
            entries=[('inner',inside,risk),('outer',outside,risk),('cross',cross,risk),('full',total,risk),
                     ('inner_bias',err.mean(1),1),('outer_bias',x.mean(1),1),
                     ('T_share',t[:,1],t[:,0]),('M_share',t[:,2],t[:,0])]
            for b,key in enumerate(PARTS):
                entries.extend([(key,terms[:,:,b].mean(1),1),
                                (key+'_inner', (terms[:,:,b]*err[:,::-1]).mean(1),risk)])
            for name,num,den in entries:
                est,d=ratio(num,den,wt)
                write('conditional','sigma cap grid method quantity value lo hi',
                      s,int(CAPS[k]),grid,prefix,name,est,*limits(d))
        a0=a['risk0']
        a1=a['risk1'][:,0]
        for j2,name in enumerate(METHODS):
            ray=a1 if name=='flow' else a0[:,j2]
            for label,den in [('ray_mse',1.),('ray_vs_flow',a1),('ray_vs_line',a0[:,0])]:
                est,d=ratio(ray,den,wt)
                write('conditional','sigma cap grid method quantity value lo hi',
                      s,int(CAPS[k]),grid,name,label,est,*limits(d))
                if label=='ray_vs_flow' and name=='line':
                    print('P3 line/flow integrated ray MSE',np.round([est,*limits(d)],4))
        est,d=ratio(gap[0],gap[1],wt)
        write('conditional','sigma cap grid method quantity value lo hi',
              s,int(CAPS[k]),grid,'line','inner_vs_flow',est,*limits(d))
        print('line/flow model inner MSE',np.round([est,*limits(d)],4))


def speed_report(s,groups):
    z=stack(groups,'time','times')
    trials=np.median(z[...,:4],axis=3)
    n=stack(groups,'time','matched')
    pays=stack(groups,'time','price')
    for j,name in enumerate(ARM[:4]):
        for k in range(9):
            ns=trials[:,:,k,j]
            ratios=n[:,:,k,j]
            paid=ratios.mean((0,1))
            write('time','sigma method cap ns_median ns_mean ns_p10 ns_p90 iid64_mean iid32_mean',
                  s,name,int(CAPS[k]),np.median(ns),np.mean(ns),*np.quantile(ns,[.1,.9]),*paid)
    print('Time',s,'median microseconds by cap, warm line and flow, one-off line and flow')
    print(np.round(np.median(trials,axis=(0,1))/1000,2))
    for cold in (0,2):
        factor=trials[...,cold]/trials[...,cold+1]
        print('one-off' if cold else 'warm','line/flow paired median',np.round(np.median(factor,(0,1)),3))
        metric(s,'line','clock_ratio'+str(cold),trials[...,cold].mean(1),trials[...,cold+1].mean(1))
    for j in (0,1):
        rates=z[...,4+j]/pays[...,j]
        print(64>>j,'median iid ns/row',np.round(np.median(rates,(0,1,3)),2))
    if s!='clean':
        chk=get('checktime',groups[0])
        t=chk['times']
        for b in range(2):
            for m in range(2):
                other=chk['second'][:,:,:,0,b] if m else t[:,:,:,4+b]
                mismatch=np.median(t[...,m]/other,2)
                for k in range(9):
                    write('validation','sigma method bits cap paired_elapsed_ratio p10 p90',
                          s,ARM[m],64>>b,int(CAPS[k]),np.median(mismatch[:,k]),*np.quantile(mismatch[:,k],[.1,.9]))
        print('direct recheck median f64 line / matched iid time',
              np.round(np.median(t[...,0]/t[...,4],(0,2)),3))


def external():
    a=load(OUT/'external.npz')
    t=np.median(a['times'],axis=0)
    simd=np.median(a['simd'],axis=0)
    print('\nImplementation sensitivity: fresh competitors',SIMD)
    for b in (0,1):
        print('best kernel index by cap',64>>b,np.argmin(simd[:,b],axis=1))
        factor=simd[:,b,2]/np.min(simd[:,b],axis=1)
        print('grant extra samples vs k=8',np.round(factor,3))
        for k,B in enumerate(CAPS):
            for j,label in enumerate(SIMD):
                write('samplers','bits cap kernel ns',64>>b,int(B),label,simd[k,b,j])
        for s in SCALE[1:]:
            for name in ('line','flow'):
                print('optimistic iid',s,name,64>>b,'clock ratios',
                      np.round(SERIES[s,name,'warm'+str(64>>b)][:,0]*factor,3))
    for cold in (0,1):
        print('External one-model wrapper median ms',('warm','one-off')[cold],EXTERNAL)
        print(np.round(t[:,:,cold]/1e6,4))
        for k,B in enumerate(CAPS):
            for j,name in enumerate(EXTERNAL):
                write('external','oneoff method cap ns',cold,name,int(B),t[k,j,cold])
        for s,groups in (('.002',(1,3,5,7)),('.004',(2,4,6,8))):
            pred=stack(groups,'pred','pred')[...,0]
            n=int(get('obs',groups[0])['n'])
            p=stack(groups,'obs','hit').sum(2)/n
            l=((pred-p[:,:,None,None])**2-(p*(1-p)/(n-1))[:,:,None,None]).mean(1)
            for k,B in enumerate(CAPS):
                for j,name in enumerate(EXTERNAL[1:-1],1):
                    paid=np.flatnonzero(t[:,j,cold]<=t[k,0,cold])
                    if not len(paid):
                        continue
                    h=paid[-1]
                    value,dist=ratio(l[:,k,0],l[:,h,MAIN.index(name)])
                    write('elapsed','sigma oneoff cap competitor competitor_cap time_ratio mse_ratio lo hi',
                          s,cold,int(B),name,int(CAPS[h]),t[h,j,cold]/t[k,0,cold],value,*limits(dist))


def report():
    print('Paired start bootstrap',REPS,'starts',COUNT,'conditional on timing prices and layout.')
    print('All intervals are pointwise percentile unless marked simultaneous. Below one wins.')
    print('Caps',CAPS)
    for s,groups in zip(SCALE,((0,),(1,3,5,7),(2,4,6,8))):
        model_scores(s,groups)
        speed_report(s,groups)
        if s!='clean':
            mechanisms(groups[0],s)
    simultaneous()
    external()
    save()


if __name__=='__main__':
    report()
