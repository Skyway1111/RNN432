"""Instability incidence under crossed donor and learner gradients."""
from scipy.stats import beta
from report import intervals
from stress import *
from measure import panel,evaluate,METRICS
from recount import direct,logits

KEEP=('ce','peakCE','hit','last','Hhit','Ihit','Ice','ce10','Hlast','flip','wrong')

def tally(rep,ks):
    for k in ks:
        tic=monotonic()
        data=read(f'instability{rep}_{k}')
        rows=[]
        ncheck=0
        worst=0.
        for r,w in enumerate(data['w']):
            i=GROUP*k+r
            x=panel(NEW+1500+300*rep+i,q=0)
            val=np.stack([evaluate(p,x,len(x)) for p in w])
            base=logits(w[-1,0],x).argmax(1)
            for m in (range(len(NAMES)) if r==0 else (2,7,8,9,10)):
                z=logits(w[-1,m],x)
                got=direct(x,z,len(x),base,w[-1,m])
                worst=max(worst,np.max(abs(got-val[-1,m])/(1+abs(got))))
                np.testing.assert_allclose(got,val[-1,m],rtol=1e-8,atol=1e-8)
                ncheck+=1
            mask=(x[:,:9]>x[:,9,None]).sum(1)==1
            comp=(val[...,1]-mask.mean()*val[...,26])/(1-mask.mean())
            rows.append(np.concatenate([val[...,[METRICS.index(key) for key in KEEP]],comp[...,None]],-1))
        save(f'badcount{rep}_{k}',val=np.stack(rows),offsets=data['offsets'],err=data['err'])
        print('stress panel',rep,k,'elapsed',monotonic()-tic,'verified',ncheck,'max scaled',worst)

def pack(rep):
    obs=[read(f'badcount{rep}_{k}') for k in range(CNT//GROUP)]
    z=dict(ids=NEW+np.arange(CNT),names=NAMES,metrics=(*KEEP,'Cce'),grid=GRID,
           val=np.concatenate([x['val'] for x in obs]),
           offsets=np.concatenate([x['offsets'] for x in obs]),err=np.stack([x['err'] for x in obs]))
    dst=HERE/f'failure{rep}.npz'
    if dst.exists():
        with np.load(dst) as f:
            for key,value in z.items():
                np.testing.assert_array_equal(value,f[key],err_msg=key)
    else:
        np.savez_compressed(dst,**z)
    print('verified',dst.name,dst.stat().st_size,digest(*z.values()))

def report(rep):
    with np.load(HERE/f'failure{rep}.npz') as z:
        C=z['val']
        print('FAILURE',rep,'N',len(C),'constraint error max',z['err'].max())
        labels=list(z['names'])
        def hits(k,t=-1):
            return (C[:,t,labels.index(k),0]>10).astype(float)
        tests=[('F1 I',hits('I'),.8),('F1 minus shift',-hits('shift'),-.05),('F1 release',hits('release'),.5),
               ('F2 minus binary',-hits('binary'),-.1),('F2 earlier - binary',hits('earlier')-hits('binary'),.5),
               ('F3 liveJ - liveErr',hits('liveJ')-hits('liveErr'),.2),
               ('F4 I - .10 refreshed',hits('I')-hits('tenPct'),.5),('F5 tiny',hits('tiny'),.1)]
        intervals([(*r,'all') for r in tests],np.ones(len(C),bool),START+7902)
        print('Two-sided exact Bonferroni for degenerate marginal counts [0, upper] or [1-upper,1]; absolute upper',
              beta.ppf(1-.025/len(tests),1,len(C)))
        print('rows CE>10 counts across',GRID,'median p95 max meanCE, max seed, I vs complement CE in worst, mean last-choice rate, hit, median block displacement a/R/O excluding one imposed weight')
        for k,key in enumerate(labels):
            v=C[:,:,k]
            ce=v[:,:,0]
            bad=ce>10
            peak=ce[:,-1].argmax()
            print(f'{key:12}',bad.sum(0),np.quantile(ce[:,-1],[.5,.95,1]),z['ids'][peak],
                  v[peak,-1,6],v[peak,-1,-1],v[:,-1,3].mean(),v[:,-1,2].mean(),np.median(z['offsets'][:,-1,k],0))
        print('nonfinite values',np.sum(~np.isfinite(C)))
        for k in ('I','release','tiny','liveErr','liveJ','binary','earlier','onePct','tenPct','pulse','readout','hidden'):
            bad=hits(k)>0
            print('failure overlap vs I',k,'both',np.sum(bad&(hits('I')>0)),'exclusive',np.sum(bad&(hits('I')==0)))

if __name__=='__main__':
    mode,rep,*args=sys.argv[1:]
    rep=int(rep)
    if mode=='score':
        tally(rep,list(map(int,args)) or range(CNT//GROUP))
    elif mode=='pack':
        pack(rep)
    elif mode=='show':
        report(rep)
    else:
        raise ValueError(mode)
