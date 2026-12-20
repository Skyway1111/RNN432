"""Paired cross-half and distinct-context estimands. Negative unbiased squares stay in."""
from bench import *

IDX={m:i for i,m in enumerate(METHODS)}
P=IDX['pair']
S=IDX['s4']
def fmt(v):
    return ' '.join(f'{x:.8g}' for x in np.asarray(v).ravel())

def outer(x):
    n=x.shape[-1]
    return (x.sum(-1)**2-(x*x).sum(-1))/(n*(n-1))

def orient(x,y):
    n=x.shape[-1]
    return (x.sum(-1)*y.sum(-1)-(x*y).sum(-1))/(n*(n-1))

def weights():
    a=rng(5455000).multinomial(DIRECTIONS,np.full(DIRECTIONS,1./DIRECTIONS),size=(NBOOT,6))
    a=a.reshape(NBOOT,-1)/(6*DIRECTIONS)
    return np.vstack([np.full(a.shape[1],1./a.shape[1]),a])

def sample_means(a,freq):
    return (freq@a.reshape(6*DIRECTIONS,-1)).reshape(len(freq),*a.shape[2:])

def limits(stat):
    delta=stat[1:]-stat[0]
    sd=stat[1:].std(axis=0,ddof=1)
    assert (sd>0).all()
    crit=np.quantile(np.max(abs(delta/sd).reshape(len(delta),-1),1),.95)
    return np.stack([stat[0],*np.quantile(stat[1:],[.025,.975],axis=0),stat[0]-crit*sd,stat[0]+crit*sd],axis=-1)

def summary(q,r,mac,active):
    y,z=r
    mu=(y+z)*.5
    var=mu-y*z
    err=q-mu
    mats=dict(acc=q.mean(-1),bias=err.mean(-1),risk=((q-y)*(q-z)).mean(-1),bias2=outer(err),
              charge=mac.mean(-1),iid=np.mean(var/np.floor(mac/2880),-1),
              sparse=np.mean(var/np.floor(mac/active),-1))
    return np.stack(list(mats.values()),-1)

def reduce_case(f,t):
    c=f['c']
    p=f['p']
    r=t['count']/NHALF
    x=np.stack([cond(e,c) for e in p])
    y,z=np.stack([cond(e,c) for e in r])
    g=t['active'].mean(0).reshape(-1,10,16).sum(2)
    act=320+16*g[:,:9].sum(-1)+10*g[:,9]
    mac=f['mac']
    mean=(y+z)*.5
    tab=summary(x,(y,z),mac,act)
    q=p-r[:1]
    fine=(q*(p-r[1:])*masses(c)).sum((2,3)).mean(1)
    cap=mac[P]
    within=r.mean(0)-r.prod(0)
    strat=(within*masses(c)**2).sum((1,2))/np.floor(cap/(21*2880))
    m=mean-y*z
    var=mean.mean()-outer(mean)
    force=x[P]-x[S]
    old=mean-x[S]
    fractions=f['live']
    extra=np.asarray([var,mean.mean(),m.mean(),act.mean(),strat.mean(),(m/np.floor(1.5*cap/2880)).mean(),
                      (m/np.floor(cap.mean()/2880)).mean(),(m/np.floor(1.25*cap/2880)).mean(),
                      (fractions[:,3]<fractions[:,2]).mean(),(fractions[:,3]==0).mean(),
                      fractions[:,3].mean(),(fractions[:,0]/cap).mean(),(mac[IDX['points']]/cap).mean(),
                      (old*force).mean(),(force**2).mean(),orient(old,force),outer(force)])
    band=(q*(p-r[1:])).mean(2)
    bmass=7*masses(c)[:,0]
    eres=(p-r.mean(0)).mean(2)
    return dict(tab=tab,metrics=extra,fine=fine,est=x,c=c,count=t['count'].astype('u1'),mac=mac.astype('u4'),
                timing=f['clocks'],active=act,work=f['main_cost'].mean(0),
                sub=np.stack([(band*bmass).mean(1),(eres*bmass).mean(1)],-1),ref=np.stack([y,z]))

def analyse(d,verbose=True):
    a=d['tab']
    aux=d['metrics']
    w=weights()
    u=sample_means(a,w)
    v=sample_means(aux,w)
    get=lambda i:u[...,i]
    acc,bias,risk,b2,work,iid,sparse=[get(i) for i in range(7)]
    main=risk[...,P]
    comparisons={'MSE/s4':main/risk[...,S], 'bias2/s4':b2[...,P]/b2[...,S],
                 'bias2*work/s4':b2[...,P]*work[...,P]/(b2[...,S]*work[...,S]),
                 'MSE/s10':main/risk[...,IDX['s10']], 'MSE/near10':main/risk[...,IDX['near10']],
                 'MSE/live':main/risk[...,IDX['live']]}
    print('Joint primary family, PCG64 5455000, 20000 within-base paired direction draws. Point, marginal p025 p975, joint lower upper.')
    ci=limits(np.stack(list(comparisons.values()),-1))
    for i,name in enumerate(comparisons):
        for s,sig in enumerate(SCALES): print(sig,name,fmt(ci[s,i]))
    if not verbose: return
    tests={'conditional MSE':main,'s4 conditional MSE':risk[...,S],'bias':bias[...,P],'bias2':b2[...,P],
           's4 bias2':b2[...,S],'MSE/dense':main/iid[...,P],'MSE/sparse':main/sparse[...,P],
           'MSE/pooled iid':main/v[...,6],'MSE/dense charge125':main/v[...,7],
           'MSE/dense charge150':main/v[...,5],'MSE/strat':main/v[...,4],
           'conditional correction slope':v[...,13]/v[...,14],'outer correction slope':v[...,15]/v[...,16],
           'iid breakeven MAC':2880*v[...,0]/b2[...,P],
           'bias2/iid at 240 mean costs':b2[...,P]*work[...,P]*240/(2880*v[...,0])}
    for tag in ['rank','near4','splitX','early','collapsed','points']:
        tests['MSE/'+tag]=main/risk[...,IDX[tag]]
    c2=limits(np.stack(list(tests.values()),-1))
    for s,sig in enumerate(SCALES):
        print('Secondary family',sig,'method. Estimate, marginal p025 p975, joint lower upper.')
        for i,k in enumerate(tests): print(sig,k,fmt(c2[s,i]))
        print('Methods acc bias conditional_MSE ideal_bias2 work denseMSE activeMSE cellMSE median_us(excl first model, pair includes collapsed audit)')
        for i,k in enumerate(METHODS):
            print(sig,k,fmt(u[0,s,i]),fmt([d['fine'][:,:,s,i].mean(),np.median(d['timing'][:,:,s,i].ravel()[1:])*1e6]))
        print('Vfull meanTruth Vcond activeCost balancedMSE iid150 iidMean iid125 liveInterrupt liveFallback liveRounds liveSpentFrac pointSpentFrac crossCond change2Cond crossOuter change2Outer')
        print(sig,fmt(v[0,s]))
        print('mean primary charged MAC, algebra, integrals, uncharged switch diagnostic',fmt(d['work'][:,:,s].mean((0,1))))
        print('primary charge quantiles 0,.1,.5,.9,.99,1',fmt(np.quantile(d['mac'][:,:,s,P],[0,.1,.5,.9,.99,1])))
        print('Negative estimates kept (of 108), s4,bivariate bias2',fmt((a[:,:,s,:,3]<0).sum((0,1))[[S,P]]))
        print('By base. pair MSE, s4 MSE, ratio [direction percentile 95], pair bias2, s4 bias2, signed biases, pair/near10, /dense, /active, /point, /live, pair work, implied iid floor at 240 charges.')
        for b,name in enumerate(NETS):
            g=a[b,:,s]
            boot=w[1:,b*DIRECTIONS:(b+1)*DIRECTIONS]
            ratio=(boot@g[:,P,2])/(boot@g[:,S,2])
            row=g.mean(0)
            h=row[P]
            print(sig,name,fmt([h[2],row[S,2],h[2]/row[S,2],*np.quantile(ratio,[.025,.975]),h[3],row[S,3],h[1],row[S,1],
                                    h[2]/row[3,2],h[2]/h[5],h[2]/h[6],h[2]/row[-2,2],h[2]/row[-1,2],h[4],aux[b,:,s,0].mean()*2880/(240*h[4])]))
    diagnostics(d)

def diagnostics(d):
    x=d['est']
    r=d['ref']
    c=d['c']
    for s,sig in enumerate(SCALES):
        k=c[:,:,s,:,2]
        U=c[:,:,s,:,5]
        early=(c[:,:,s,:,:2].min(-1)>=2)&(U>0)
        masks={'k2-6':k<=6,'k7-8':(k==7)|(k==8),'k9':k==9,'early signs':early,'other':~early,
               'U>.6':U>.6,'U<=0':U<=0,'near tie':np.minimum(-np.diff(c[:,:,s,:,3:],axis=-1)[...,0],-np.diff(c[:,:,s,:,3:],axis=-1)[...,1])<.1}
        y=r[:,:,s,0]; z=r[:,:,s,1]
        print(sig,'subgroup N, corrected conditional MSE / signed bias for',*METHODS)
        for name,m in masks.items():
            ps=np.moveaxis(x[:,:,s],2,-1)[m]
            e=ps-y[m,None]
            f=ps-z[m,None]
            print(name,m.sum(),fmt((e*f).mean(0)), '/',fmt((.5*(e+f)).mean(0)))
        print(sig,'effect by X band. Weighted within-cell MSE, contribution to overall bias. Order low mid high.')
        for i in [S,3,4,5,6,P,P+1]:
            print(METHODS[i],fmt(d['sub'][:,:,s,i].mean((0,1)).T))
        print(sig,'Absolute conditional residual vs noisy reference p50 p90 p99 max')
        for i in [S,3,P,P+1,-1]:
            print(METHODS[i],fmt(np.quantile(abs(x[:,:,s,i]-(y+z)*.5),[.5,.9,.99,1.])))
        change=x[:,:,s,P]-x[:,:,s,S]
        target=(y+z)*.5-x[:,:,s,S]
        stable=(y-x[:,:,s,S])*(z-x[:,:,s,S])>0
        def signs(label,diff,true):
            print(sig,label,'N false true ties',diff.size,(diff*true<0).sum(),(diff*true>0).sum(),(diff*true==0).sum())
        signs('correction on same contexts',change,target)
        signs('both reference halves agree on direction',change[stable],target[stable])
        signs('same-panel integrated correction',change.mean(-1),target.mean(-1))
        h=CONTEXTS//2
        a=np.stack([change[...,:h].mean(-1),change[...,h:].mean(-1)])
        b=np.stack([target[...,h:].mean(-1),target[...,:h].mean(-1)])
        signs('independent opposite-context halves',a,b)
        print('references noisy, sign counts descriptive, cross-context slope uses all distinct pairs')
    print('Effective noise change, signs opposite to measured change, by estimator')
    measured=r[:,:,1].mean((2,3))-r[:,:,0].mean((2,3))
    for i in (0,S,3,P,-2,-1):
        delta=x[:,:,1,i].mean(-1)-x[:,:,0,i].mean(-1)
        print(METHODS[i],(delta*measured<0).sum(),(delta*measured==0).sum(),len(delta.ravel()),fmt([delta.mean(),measured.mean()]))

def score():
    rows=[]
    hashes=[hashlib.sha256(),hashlib.sha256()]
    for i,(b,j,s,w,c) in enumerate(cases()):
        f,t=[dict(np.load(loc(name,i))) for name in ('forecast','reference')]
        np.testing.assert_array_equal(w,f['w'])
        np.testing.assert_array_equal(c,f['c'])
        for h,v in zip(hashes,[f,t]): hash_data(h,v)
        rows.append(reduce_case(f,t))
    print('ordered SHA256, forecast without clocks and reference',*(h.hexdigest() for h in hashes))
    arr={k:np.stack([row[k] for row in rows]).reshape(6,DIRECTIONS,2,*a.shape) for k,a in rows[0].items()}
    print('all bases and two paired scales, PCG64 keys per freeze. table dimensions',arr['est'].shape,'FP64 checks',NHALF*arr['count'].size)
    save={k:v for k,v in arr.items() if k not in ('ref','c')}
    save.update(c=arr['c'][:,:,0],est=arr['est'].astype('f4'),active=arr['active'].astype('f4'),methods=METHODS)
    np.savez_compressed(TMP/'summary.npz',**save)
    analyse(arr)

def quick(path=HOME):
    # Independent reweighting from raw counts and single-precision forecasts.
    from scipy.special import erfc
    a=dict(np.load(path/'summary.npz'))
    c=a['c']
    u=erfc(c[...,5:2:-1]/np.sqrt(2))
    prob=-np.diff(np.concatenate([u,np.zeros_like(u[...,:1])],axis=-1),axis=-1)/u[...,:1]
    r=(a['count'].astype(float).mean(-2)/NHALF*prob[:,:,None,None]).sum(-1)
    e=a['est'].astype(float)-r.mean(3)[:,:,:,None]
    y=a['est']-r[:,:,:,0:1]
    z=a['est']-r[:,:,:,1:]
    mse=(y*z).mean(-1)
    n=e.shape[-1]
    cross=(n*e.mean(-1)**2-(e*e).mean(-1))/(n-1)
    np.testing.assert_allclose(a['tab'][...,2],mse,atol=1e-9,rtol=0)
    np.testing.assert_allclose(a['tab'][...,3],cross,atol=1e-9,rtol=0)
    np.testing.assert_equal(a['mac'].mean(-1),a['tab'][...,4])
    assert (a['mac'][:,:,:,-2:]<=a['mac'][:,:,:,P:P+1]).all()
    print('Independent rescore from counts, max changes',fmt([abs(mse-a['tab'][...,2]).max(),abs(cross-a['tab'][...,3]).max()]))
    analyse(a,False)

def smoke():
    b,j,s,w,c=next(cases(True))
    f=forecast(b,j,s,w,c,True)
    t=reference(b,j,s,w,c,True)
    u=reduce_case(f,t)
    e=u['est'][P]-u['ref'].mean(0)
    np.testing.assert_allclose(u['tab'][P,3],np.outer(e,e)[~np.eye(len(e),dtype=bool)].mean(),atol=1e-18)
    print('score smoke explicit pairs agree, metrics',fmt(u['tab'][P]))

if __name__=='__main__': globals()[sys.argv[1]]()
