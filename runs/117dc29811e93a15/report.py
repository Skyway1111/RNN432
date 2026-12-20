"""Fixed-base and learner-stratified uncertainty. Arrays are read-only."""
from pathlib import Path
import numpy as np
from study import D,BASE,TMP,flux
from panel import K,SETUP
R=20000

def rms(x):
    return np.sqrt(np.mean(x*x))

def load(name):
    return np.load(D/(name+'.npy'))

def four():
    a=load('p4')
    v=load('v4')
    p=a[:,:,:,0].mean(-1)
    cost=SETUP+a[:,:,:,1].sum(-1)
    r=v[:,:,:2].mean(-1)
    angular=v[:,:,6]
    print('PRIMARY n4 16 fresh d4 learners, 8 edits N(0,.05²) each, all included')
    print('K',K,'uniform error',flux(4,K)[1],'K18',flux(4,18)[1])
    print('max abs vs K18 per sign/whole, mass closure, permutation+scale, skinny cases, total negative mass')
    print(np.abs(a[:,:,:,0]-v[:,:,:2]).max(),abs(p-r).max(),abs(v[:,:,2:4]-1).max(),
          abs(a[:,:,:,0]-v[:,:,4:6]).max(),a[:,:,:,8].sum(),a[:,:,:,9].sum())
    print('K18 and independent numerical angle rms/max vs forecast',rms(p-r),rms(p-angular),abs(p-angular).max())
    print('architecture-independent once-only setup 4096 inside charged MAC incl constants')
    print('all min mean max mac',cost.min(),cost.mean(),cost.max(),'mean leaves wins faces edges cuts splits',
          a.sum(axis=2).mean((0,1))[[3,4,5,6,2,7]])
    print('mean accuracy and range',p.mean(),p.min(),p.max(),'prefix sign conditional range',a[...,0].min(),a[...,0].max())
    print('angular 2-symbol conditional control actual MAC / solver mean, min/max, full validation mean MAC')
    print((v[:,:,17]/cost).mean(),(v[:,:,17]/cost).min(),(v[:,:,17]/cost).max(),v[:,:,7].mean())
    print('point samples raw & floor QMC, rounded Sobol, rank group means',v[:,:,13:16].mean((0,1)))
    print('BASE mean p; mean MAC M; RMS solver vs K18, vs independent; expected iid, actual iid, shifted, Sobol↑, Sobol floor, ranks↑, angular matched')
    x=(p-r)**2
    y=(p-angular)**2
    iid=r*(1-r)/(cost//96)
    sq=(v[:,:,[8,9,10,11,12,16]]-r[:,:,None])**2
    for b in range(len(p)+1):
        i=slice(None) if b==len(p) else b
        print(b if i!=slice(None) else 'all',*[f'{t:.6g}' for t in
              (p[i].mean(),cost[i].mean()*1e-6,np.sqrt(x[i].mean()),np.sqrt(y[i].mean()),
               np.sqrt(iid[i].mean()),*np.sqrt(sq[i].reshape(-1,6).mean(0)))])
    for n,c in [('uniform',np.full_like(p,.25)),('rank-mean',v[:,:,18]),('frozen covariance',v[:,:,19]),
                ('ADF marginal product',v[:,:,20]),('ADF full covariance',v[:,:,21])]:
        print(n,'bias',np.mean(c-r),'rms',rms(c-r))
    coef=flux(4,K)[1]
    print('truncation² / (distance observed to QMC minus truncation)², real arithmetic only',
          coef**2/np.mean(np.maximum(abs(p-v[:,:,10])-coef,0)**2))
    print('solver RMS edited-minus-reference perturbation after within-base centering vs known means')
    for n,c in [('K18',p),('independent',angular),('Sobol',v[:,:,10]),('nested matched',v[:,:,16])]:
        diff=c-r
        print(n,rms(diff-diff.mean(axis=1,keepdims=True)))
    print('RMS spread of p within bases',rms(p-p.mean(axis=1,keepdims=True)))
    timing=TMP/'time4.npy' if (TMP/'time4.npy').exists() else D/'timing4.npy'
    if timing.exists():
        t=np.load(timing)
        print('warm medians solver and iid/QMC ms',1e3*np.median(t[:,1:6],axis=0))
        print('wall up powers Sobol per first copy banked median N, RMS vs K18',np.median(t[:,7]),rms(t[:,8]-r[:,0]))
    return np.stack([x,y,iid,sq[:,:,2],(v[:,:,10]-angular)**2],axis=2).mean(1)

def ratios4(x):
    return np.stack([x[...,0]/x[...,2],x[...,0]/x[...,3],x[...,1]/x[...,4]],axis=-1)

def stats10(data):
    z,sq,cost,iid,qmc=np.moveaxis(data,-1,0)
    # Each element still indexes the six fixed noisy bases.
    v=(sq-z*z)*384/383
    u=z-sq+v
    return np.stack([(z-iid).mean(-1),(z-qmc).mean(-1),v.mean(-1)/u.mean(-1),
                     (cost*v).mean(-1)/2880/u.mean(-1)],axis=-1)

def ten():
    a=load('p10')
    v=load('v10')
    w=load('whole')
    p=a[:,:,0];cost=a[:,:,1]+SETUP
    iid=v[:,:,1]/v[:,:,0]
    qmc=v[:,:,3]/v[:,:,2]
    print('PRIMARY n10 six familiar public bases × one .004 fresh Gaussian edit × 384 independent prefix directions, all included')
    print('audited conditional directional ranges',p.min(),p.max(),'skinny',a[:,:,8].sum(),
          'negative accumulated max',a[:,:,9].max(),'total',a[:,:,9].sum())
    print('counts iid, QMC, unconditional Gaussian truth',v[:,:,0].sum(),v[:,:,2].sum(),2*w[:,0].sum())
    print('work mean, leaves, win, actual facets, edges, gates1/2/3, rank1/2/3',a.mean((0,1))[[1,3,4,5,6,14,15,16,17,18,19]])
    audit=load('audit10')
    print('k18 discrepancy, total-mass error, negative, thin faces',abs(audit[:,:,0]-p).max(),
          abs(audit[:,:,1]-1).max(),audit[:,:,2].max(),audit[:,:,3].sum())
    true=w[:,1:]/w[:,0,None]
    print('BASE pbar, truth, SEref, err,direction SE; conditional mean residual vs iid/QMC; conditional RMS vs iid/QMC; MAC M, between share, risk / iid')
    z=np.stack([p,p*p,cost,iid,qmc],axis=2)
    for b,key in enumerate(BASE):
        m=stats10(z[b:b+1].mean(axis=1))
        t=true[b].mean()
        print(key,*[f'{val:.7g}' for val in (p[b].mean(),t,np.sqrt(t*(1-t)/(2*w[b,0])),p[b].mean()-t,
              p[b].std(ddof=1)/np.sqrt(384),*m[:2],rms(p[b]-iid[b]),rms(p[b]-qmc[b]),cost[b].mean()*1e-6,*m[2:])])
    print('conditional RMS vs iid, Sobol↑, Sobol floor, iid nominal SE; max errors iid Sobol↑')
    print(rms(p-iid),rms(p-qmc),rms(p-v[:,:,4]/v[:,:,0]),np.sqrt(np.mean(p*(1-p)/v[:,:,0])),
          np.max(abs(p-iid)),np.max(abs(p-qmc)))
    print('unconditional one random outer average (truth-half product correction), by number of directions')
    for l in (32,96,192,384):
        estimate=p[:,:l].mean(axis=1)
        actual=((estimate-true[:,0])*(estimate-true[:,1])).mean()
        var=(true[:,0]+true[:,1])/2-true[:,0]*true[:,1]
        nominal=np.mean(var/np.floor(cost[:,:l].sum(1)/2880))
        print(l,'B MAC',cost[:,:l].sum(1).mean()*1e-9,'observed MSE, iid MSE, ratio',actual,nominal,actual/nominal)
    return z

def joint(x,z):
    rng=np.random.default_rng(5588000)
    idx=rng.integers(0,len(x),size=(R,len(x)))
    boot4=ratios4(x[idx].mean(axis=1))
    boot10=np.empty((R,4))
    for i in range(0,R,250):
        vals=[]
        for base in z:
            idx=rng.integers(0,len(base),size=(250,len(base)))
            vals.append(base[idx].mean(axis=1))
        boot10[i:i+250]=stats10(np.stack(vals,axis=1))
    observed=np.r_[ratios4(x.mean(0)),stats10(z.mean(axis=1))]
    bootstrap=np.column_stack([boot4,boot10])
    se=bootstrap.std(0,ddof=1)
    radius=np.quantile(np.max(abs((bootstrap-observed)/se),axis=1),.95)
    print('joint n4 resample 16 learners with their 8 edits, n10 directions independently within each fixed copy, 20000 resamples')
    print('95% simultaneous max-standardized factor',radius)
    for name,v,d in zip(['n4 vs K18 MSE over iid','n4 vs K18 MSE over Sobol↑','n4 vs independent MSE over Sobol↑',
                         'n10 conditional minus iid','n10 conditional minus Sobol↑','n10 between share',
                         'n10 between × work over full iid'],observed,se*radius):
        print(name,f'{v:.9g} [{v-d:.9g}, {v+d:.9g}]')
    print('Risk ratio lower ends may be negative by symmetric construction. Fixed weights or learner-resampling level as specified.')

if __name__=='__main__':
    np.set_printoptions(precision=12,linewidth=180)
    x=four()
    z=ten()
    joint(x,z)
