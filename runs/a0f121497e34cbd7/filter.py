"""Constrained threshold alternatives at fixed single-positive-pulse response."""
from report import *
from scipy.special import ndtri

RULES = ('trained','minimum','variance','opposite','maximum')


def context(seed,i,n):
    p = Panel([seed,i],n)
    x = p.x
    rank = (-x[:,:9]).argsort(1).argsort(1)
    lo = x[:,:9][rank==1]
    prob = np.random.default_rng([seed,i,1]).random(rank.shape)*ndtr(lo[:,None])
    lower = np.where(rank<2,x[:,:9],ndtri(prob))
    assert np.all(np.sort(lower,axis=1)[:,-2:]==np.sort(x[:,:9],axis=1)[:,-2:])
    return p,lower


def reading(w,p,lower):
    h = forward(w,p.x[:,:9])
    delta = forward(w,lower)-h
    leader = forward(w,p.donor[:,:9])-h
    return h,delta,leader


def constrained(w,c,cal):
    q = -w.Wh[c]/w.Wi[c]
    u = impulse.pulse(w)[1]
    h,d,_ = reading(w,*cal)
    sigma = h.std(0)
    fallback = np.maximum(abs(w.Wi),np.max(abs(u),0))
    sigma = np.where(sigma>0,sigma,np.where(fallback>0,fallback,1.))
    theta = q*sigma
    _,sv,v = np.linalg.svd(u/sigma,full_matrices=True)
    rank = (sv>sv[0]*1e-14).sum()
    null = v[rank:].T
    def correction(a,b):
        return (null@np.linalg.lstsq(a/sigma@null,b,rcond=1e-12)[0])/sigma
    optimum = correction(d,-d@q)
    general = correction(h,cal[0].maximum[-1]-h@q)
    unit = null@(null.T@theta)/sigma
    rows = np.stack((q,q-unit,q+optimum,q-optimum,q+general))
    np.testing.assert_allclose((rows-q)@u.T,0,atol=2e-8)
    fit = ((d@rows.T)**2).mean(0)
    residual = ((h@rows.T-cal[0].maximum[-1,:,None])**2).mean(0)
    assert fit[2]<=min(fit)+1e-8 and residual[4]<=min(residual)+1e-8
    return rows,rank,sigma


def cancel(z,q,j):
    v = z*q
    a = v[:,j]
    b = v.sum(1)-a
    all2 = ((a+b)**2).mean()
    each = (v**2).mean(0)
    denom = (a@a+b@b)
    return np.r_[1-all2/max(each.sum(),1e-80),-2*(a@b)/max(denom,1e-80),
                 np.sqrt(all2),np.sqrt(each.sum()),np.sqrt(each[j]),np.sqrt((b*b).mean())]


def trial(w,cal,test,audit=False):
    p,lower = test
    a,r,o = w
    gam,u = impulse.pulse(w)
    c = selected(gam,a)[0]
    j = strongest(w,u)[c]
    q,rank,sigma = constrained(w,c,cal)
    if audit:
        from audit import transform
        other,ix = transform(w,156)
        reranked = constrained(other,int(np.where(ix==c)[0][0]),cal)[0]
        scale = other.Wi/a[ix]
        np.testing.assert_allclose(reranked*scale,q[:,ix],rtol=1e-6,atol=1e-7)
    h,delta,leader = reading(w,p,lower)
    orig = forward(w,p.x[:,9:],h)
    base = (orig@o.T).argmax(1)
    level = p.maximum[-1]
    truth = p.y
    rows = []
    for b in q:
        direct = orig.copy()
        direct[:,c] = (a[c]*(p.x[:,9]-h@b)).clip(0)
        last = (direct@o.T).argmax(1)
        z = r.copy()
        z[c] -= a[c]*(b-q[0])
        new = type(w)(a,z,o)
        pulse = impulse.pulse(new)
        drift = abs(pulse[1]-u).max()
        error = abs(pulse[0][c]-gam[c]).max()
        all_answers = (forward(new,p.x)@o.T).argmax(1)
        def effects(y):
            return np.array([len(y),(base==truth).sum(),(y==truth).sum(),(y!=base).sum(),
                            ((base==truth)&(y!=truth)).sum(),((base!=truth)&(y==base)).sum()])
        rows.append(dict(noise=cancel(delta,b,j),signal=cancel(leader,b,j),last=effects(last),
                         all=effects(all_answers),estimated=np.sqrt(np.mean((h@b-level)**2)),
                         moved=np.sqrt(np.mean((leader@b-p.step)**2)),norm=np.linalg.norm(b*sigma),
                         size=np.linalg.norm((b-q[0])*sigma),drift=np.array([drift,error])))
    assert rows[0]['last'][3]==rows[0]['all'][3]==0
    return dict(stack(rows),c=c,j=j,sign=a[c]>0,rank=rank,q=q)


def collect(dev=False,repeat=False):
    if dev:
        v = data(CACHE/'dev.npz')['w'][:4,0]
        models = v[:,[ACTIVE.index(t) for t in FOCUS[:-1]]+[-1]]
    else:
        models = native_array()[:GROUP if repeat else COUNT,[GRID.index(t) for t in FOCUS]]
    n = 1024 if dev else PANEL
    rows = []
    for i,w in enumerate(models):
        cal = context(DEV+2021 if dev else 2176982,i,n)
        test = context(DEV+2022 if dev else 2176983+int(repeat),i,n)
        rows.append(stack([trial(unpack(v),cal,test,i==0) for v in w]))
        if (i+1)%32==0:
            print('starts',i+1,'CPU',round(process_time(),2))
    if not dev:
        save('filter'+('_repeat' if repeat else ''),rows,ages=np.array(FOCUS),arms=np.array(RULES))
    return stack(rows)


def summarize(z):
    print('Pulse-preserving final threshold alternatives, n',len(z['c']))
    print('max residual in pulse states and selected gamma',z['drift'].max(axis=(0,1,2)))
    for t,age in enumerate(FOCUS):
        noise,signal = z['noise'][:,t],z['signal'][:,t]
        print('age',age,'rank/count',np.unique(z['rank'][:,t],return_counts=True))
        print('rule, median standardized norm/change, threshold RMSE, reflection RMSE, noise / signal RMS, sum of squared contributions RMS, cancellation [all j] for noise then signal')
        print('effects, last then all | answer change, correct fraction change, new wrong, same native errors')
        for j,name in enumerate(RULES):
            print(name,fmt(np.median(z['norm'][:,t,j]),np.median(z['size'][:,t,j]),np.median(z['estimated'][:,t,j]),
                           np.median(z['moved'][:,t,j]),*np.median(noise[:,j,2:4],0),*np.median(signal[:,j,2:4],0),
                           *noise[:,j,:2].mean(0),*signal[:,j,:2].mean(0)))
            summary = []
            for key in ('last','all'):
                n,b,h,m,f,d = z[key][:,t,j].sum(0)
                summary.extend((m/n,(h-b)/n,f/n,d/(n-b)))
            print('effects',fmt(*summary))
        for j,tag in enumerate(('total','j versus rest')):
            show(tag+' cancellation on lower ranks',mean(noise[:,0,j]))
            show(tag+' cancellation on M',mean(signal[:,0,j]))
            show(tag+' extra cancellation on lower',mean(noise[:,0,j]-signal[:,0,j]))
        for j in (1,2,3,4):
            show('learnt lower RMS beats '+RULES[j],mean(noise[:,0,2]<noise[:,j,2]))
            show(RULES[j]+' all calls Δ fraction correct',mean((z['all'][:,t,j,2]-z['all'][:,t,j,1])/z['all'][:,t,j,0]))
        for keep in (True,False):
            mask = z['sign'][:,t]==keep
            if mask.any():
                print('c positive?',keep,mask.sum(),'mean lower cancellation, M cancellation, median lower RMS by rule',
                      fmt(*noise[mask,0,:2].mean(0),*signal[mask,0,:2].mean(0),*np.median(noise[mask,:,2],0)))
    for k in ('noise','signal'):
        v = z[k][:,:,0]
        show(k+' change in all cancellation',mean(v[:,-1,0]-v[:,0,0]))
        show(k+' change in j cancellation',mean(v[:,-1,1]-v[:,0,1]))


if __name__=='__main__':
    if sys.argv[1]=='report':
        for file in sorted(HERE.glob('filter*.npz')):
            summarize(data(file))
    else:
        summarize(collect('dev' in sys.argv,'repeat' in sys.argv))
