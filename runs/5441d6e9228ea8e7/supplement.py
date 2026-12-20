"""Exploratory diagnostics on frozen forecasts and clocks."""
import numpy as np

from report import DIR, CAPS, N, D, NAMES, R, write, med, band, SCALES
from measure import METHODS, ceil16, quote


def extra():
    with np.load(DIR/'forecast.npz') as z:
        est=z['est']
        stats=z['stats']
    with np.load(DIR/'truth.npz') as z:
        p=z['hits'].sum(-1)/N
    with np.load(DIR/'guard.npz') as z:
        guard=z['main'].reshape(*est.shape[:-1],-1)
        gt=np.median(np.median(z['t'],2),1)
        np.testing.assert_array_equal(guard[...,:4],est[...,[0,1,4,5]])
    with np.load(DIR/'strict.npz') as z:
        strict=z['table']
        st=np.median(np.median(z['t'],2),1)
    assert np.all(strict[...,:2,3].sum(-1)<=CAPS[:,None])
    assert np.all(strict[...,2,3]<=CAPS[:,None])
    strict_h=strict[...,0,0]/6+strict[...,1,0]*(5/6)
    methods=('H','P','strict-H','strict-P','guard-H','guard-P','P-time','lattice')
    a=np.stack([est[...,0],est[...,1],strict_h,strict[...,2,0],
                guard[...,4],guard[...,5],est[...,2],est[...,3]],-1)
    vr=p*(1-p)*N/(N-1)
    loss=(a-p[:,None,None,:,None])**2-vr[:,None,None,:,None]/N
    scales=vr.mean(0)
    risk=loss.mean(0)/scales[:,None]
    nom=(CAPS//2880)[:,None,None]
    unit=risk*nom
    print('additional controls',methods,'nominal means fixed/generated',unit.mean((1,2)))
    print('mean changes from guard in nominal units',np.mean(unit[...,4:6]-unit[...,:2],axis=(1,2)))
    print("simultaneous bootstrap intervals conditional on primary phase 0 clocks")
    with np.load(DIR/'batch.npz') as z:
        batches=np.median(z['ns'],axis=2)
        models=z['models']
    direct=[]
    wrappers=[]
    paired=[]
    speeds=[]
    thresholds=[]
    batch_table=[]
    for j,cap in enumerate(CAPS):
        with np.load(DIR/f'clock0_{j}.npz') as z:
            t=med(z['t'][...,0])
            price=z['grant']
            wall=med(z['t'][...,1])
            wrappers.append([*wall[:4],*ceil16(quote(wall,z['sizes']))[0]])
            times=t[len(METHODS):].reshape(-1,3)
            sizes=z['sizes']
            gen=np.median(z['build'][:,0:2].sum(1))
            model_times=np.median(z['t'][...,0],1).reshape(6,3,-1)[:,1:]
        direct.append(price)
        for b,base in enumerate(NAMES):
            ix=slice(b*D,(b+1)*D)
            for s,sigma in enumerate(SCALES):
                rows=ceil16(quote(model_times[b,s],sizes))[0]
                ratio=loss[ix,1,j,s,0].mean()/vr[ix,s].mean()
                paired.append([cap,base,sigma,*rows,ratio*rows[0],ratio*max(rows[1:])])
        speeds.append(t[:len(METHODS)])
        for f in (1,0):
            for s,sigma in enumerate(SCALES):
                ru=unit[f,j,s]
                target=t[1]*ru[1]/ru[0]
                early=t[5]
                late=t[6]
                nstar=1/risk[f,j,s,0]
                tstar=np.interp(nstar,sizes,np.maximum.accumulate(times[:,0]))
                minimum=int(np.floor(gen/(tstar-t[0]))+1) if tstar>t[0] else -1
                thresholds.append([cap,f,sigma,*ru,t[0]/1e3,target/1e3,(target-early)/1e3,
                                   late/max(target-early,1),nstar,minimum])
        for r,n in enumerate(models):
            times0=batches[j,r]
            batch_table.append([cap,n,*(times0/1e3),*(times0[:3]/times0[6]),
                                *(times0[3:6]/times0[:3]),times0[7]/times0[6],times0[8]/times0[6]])
    speeds=np.array(speeds)
    direct=np.array(direct)
    count=direct[:,1]
    def metrics(u):
        pnom=u[...,1]
        return np.stack([pnom*count[:,0,None]/nom[...,0],pnom*count[:,1:].max(1)[:,None]/nom[...,0],
                         u[...,2],u[...,3],u[...,2]/u[...,0],u[...,3]/u[...,1],
                         u[...,0]/u[...,6],u[...,0]/u[...,7]],-1)
    lab=('P/fresh','P/bank','strict-H/nominal','strict-P/nominal','strict-H/H','strict-P/P','H/P-time','H/lattice')
    g=np.random.default_rng(5466002)
    key=np.column_stack([loss.reshape(len(loss),-1),vr])
    def draw():
        w=g.multinomial(D,np.full(D,1./D),size=(500,len(NAMES)))
        return w.reshape(len(w),-1).astype(float)@key/len(loss)
    boot=np.concatenate([draw() for _ in range(R//500)])
    bunit=boot[:,:-2].reshape(R,*risk.shape)*nom/boot[:,None,None,-2:,None]
    ci,critical_means=band(metrics(unit).mean((1,2)),metrics(bunit).mean((2,3)))
    def rivals(u):
        c=direct[:,3]
        w=np.array(wrappers)
        h,p,q=(u[...,i] for i in (0,1,7))
        scale=nom[...,0]
        return np.stack([q*c[:,0,None]/scale,q*c[:,1:].max(1)[:,None]/scale,
                         h/q*(speeds[:,0]/speeds[:,3])[:,None],p/q*(speeds[:,1]/speeds[:,3])[:,None],
                         h*w[:,4,None]/scale,h*w[:,5:].max(1)[:,None]/scale,
                         h/p*(w[:,0]/w[:,1])[:,None]],-1)
    names=('Q/fresh','Q/bank','H/Q_product','P/Q_product','outer_H/fresh','outer_H/bank','outer_H/P_product')
    alt,theta=band(rivals(unit).mean((1,2)),rivals(bunit).mean((2,3)))
    print('shifted lattice Q and outer (Python call) clocks',names,'joint critical',theta,alt.round(5))
    write('rivals.tsv','fresh target ratio lo hi critical',
          [[f,m,*alt[f,i],theta] for f in range(2) for i,m in enumerate(names)])
    print('joint over 16 means critical',critical_means)
    print('fixed then generated',lab,ci.round(5))
    strict_ci,critical=band(unit[...,2:4],bunit[...,2:4])
    print("strict upper<1 counts among 8 cells by layout [H,P]",(strict_ci[...,2]<1).sum((1,2)),'critical',critical)
    print('strict time ratios H,P',st[:,1::2]/st[:,::2])
    print('guard time ratios H,P',gt[:,1::2]/gt[:,::2])
    print('mean extra guard proxy per cap E,P',guard[...,8:10].mean((0,1,3))/CAPS[:,None])
    print("mean active core work/cap vs SIMD including padding",stats[...,:2,7:9].sum(-2).mean((0,1,3))/CAPS[:,None])
    print("all H largest abs native spent difference vs budget in ppm")
    with np.load(DIR/'forecast.npz') as z:
        delta=stats[...,:2,3].sum(-1)-z['original'][...,:2,3].sum(-1)
        print(np.max(abs(delta),axis=(0,1,3))*1e6/CAPS)
    for f in (1,0):
        interp=[]
        for j in range(4):
            cost=speeds[j,0]
            order=np.argsort(speeds[:,1])
            t0=speeds[order,1]
            if t0[0]<=cost<=t0[-1]:
                for s in range(2):
                    compare=np.exp(np.interp(np.log(cost),np.log(t0),np.log(risk[f,order,s,1])))
                    interp.append([f,CAPS[j],SCALES[s],risk[f,j,s,0]/compare])
        print("layout",f,"H/P MSE via native P log-log interpolation on bracketed levels",
              np.round([x[3] for x in interp],4))
    matched=np.array([x[-2:] for x in paired]).reshape(4,6,2,2)
    print('single perturbed clock per base & scale, mean normalized H risk by base vs fresh/bank',
          np.round(matched.mean((0,2)),5))
    write('paired.tsv','cap base sigma fresh plain sorted H_fresh H_bank',paired)
    write('sensitivity.tsv','cap fresh sigma '+' '.join(methods)+' H_us tie_P_us allowed_late_us late_speedup target_fresh_rows reuse_for_fresh',thresholds)
    write('batches.tsv','cap A H_us H_read H_gen P_us P_read P_gen fresh plain ordered H_vs_f H_read_vs_f H_gen_vs_f P_over_H P_read_over_H_read P_gen_over_H_gen bank_vs_f ordered_vs_f',batch_table)
    write('controls.tsv','fresh target ratio lo hi critical',
          [[f,m,*ci[f,i],critical_means] for f in range(2) for i,m in enumerate(lab)])


if __name__=='__main__': extra()
