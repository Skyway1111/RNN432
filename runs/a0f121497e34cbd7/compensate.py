"""When one edge stops learning, do other senders offset its lost influence?"""
from report import *


def inputs(w,p,c):
    a,r,o = w
    b = -r[c]/a[c]
    gamma,u = impulse.pulse(w)
    h = forward(w,p.x[:,:9])
    hv = forward(w,p.donor[:,:9])
    x = (hv-h)*b
    t = h@b
    d = x.sum(1)
    secant = np.divide(ndtr(t)-ndtr(t+d),d,out=-np.exp(-t*t/2)/np.sqrt(2*np.pi),where=d!=0)
    opened = x*(secant*np.sign(a[c]))[:,None]
    np.testing.assert_allclose(opened.sum(1),np.sign(a[c])*(ndtr(t)-ndtr(t+d)),atol=2e-11)
    return dict(m=x,r=opened,g=u*b,seen=(hv-h),edge=b,role=selected(gamma,a)[1],sign=a[c]>0)


def cosine(x,y):
    n = np.linalg.norm(x)*np.linalg.norm(y)
    return (x@y)/n if n else 0.


def part(d,s):
    other = d.copy()
    other[:,s] = 0
    a = d[:,s]
    b = other.sum(1)
    n,m = a@a,b@b
    val = -a@other
    best = np.where(np.arange(len(val))!=s,val,-np.inf).argmax()
    magnitude = (other*other).sum(0).argmax()
    q = np.r_[2*val.sum()/max(n+m,1e-80),n,m,(a+b)@(a+b),best,val[best]>0,magnitude,
              -cosine(a,b),-cosine(a,other[:,best]),val[best],val.sum()]
    return q,val


def scores(n,f,early,ids,s,p):
    c,j,k,r = ids
    alt = k if s==j else j
    x = f['m']-n['m']
    z = f['g']-n['g']
    u = f['r']-n['r']
    a,real = part(x,s)
    pulse,forecast = part(z,s)
    f0 = np.arange(16)!=s
    raw = np.where(f0,abs(n['edge']),-1).argmax()
    baseline = np.where(f0,(n['g']**2).sum(0),-1).argmax()
    kernel = early.T@early
    norm = np.linalg.norm(early,axis=0)
    shape = np.where(f0,kernel[s]/np.maximum(1e-30,norm),-1).argmax()
    mag = np.where(f0,abs(kernel[s]),-1).argmax()
    delayed = p.lag>=1
    direct = (f['edge'][s]-n['edge'][s])*(f['seen'][:,s]+n['seen'][:,s])/2
    repr_change = (f['seen'][:,s]-n['seen'][:,s])*(f['edge'][s]+n['edge'][s])/2
    np.testing.assert_allclose(x[:,s],direct+repr_change,atol=1e-10)
    return dict(a=a,pulse=pulse,lag0=part(x[~delayed],s)[0],lag1=part(x[delayed],s)[0],
                prob=part(u,s)[0],roles=np.array([n['role']==c,f['role']==c,n['sign']==f['sign']]),
                target=real,pred=forecast,
                rival=np.array([raw,baseline,alt,shape,mag]),
                components=np.array([direct@direct,repr_change@repr_change,direct@repr_change]))


def collect(age,repeat=False,smoke=False):
    weights = paired_array(age)
    cut = native_array()[:,GRID.index(CUT)]
    ids = sites(cut)
    arms = [a for a in ('J','K','D','zJ','zK','zD','oJ','oK','oD','lowJ','lowK','JK') if a in weights]
    n = min(len(weights[k]) for k in arms)
    if repeat:
        n = min(n,GROUP)
    if smoke:
        n = 3
    rows = []
    for i in range(n):
        c,j,k,r = ids[i]
        early = impulse.pulse(unpack(cut[i]))[1]
        p = Panel((2173300 if repeat else 2172200)+i,PANEL)
        native = inputs(unpack(weights['N'][i]),p,c)
        row = []
        for arm in arms:
            s = j if arm.endswith('J') or arm=='JK' else k if arm.endswith('K') else c
            other = inputs(unpack(weights[arm][i]),p,c)
            row.append(scores(native,other,early,ids[i],s,p))
        rows.append(stack(row))
        if (i+1)%32==0:
            print('finished',i+1,'CPU',round(process_time(),3))
    if not smoke:
        save('comp'+str(age)+('_repeat' if repeat else ''),rows,arms=np.array(arms),age=age)
    return dict(stack(rows),arms=np.array(arms),age=age)


def summary(d):
    def print_row(k,name):
        ar = d['a'][:,k]
        b = d['pulse'][:,k]
        keep = d['roles'][:,k].all(1)
        pred = b[:,4].astype(int)
        who = ar[:,4].astype(int)
        real = d['target'][:,k]
        q = d['rival'][:,k]
        print(name,fmt(ar[:,0].mean(),(ar[:,3]<ar[:,1]).mean(),ar[:,5].mean(),d['prob'][:,k,0].mean(),
                  d['lag0'][:,k,0].mean(),d['lag1'][:,k,0].mean(),keep.mean(),
                  np.median(np.sqrt(ar[:,1]/PANEL)),np.median(np.sqrt(ar[:,3]/PANEL)),
                  (pred==who).mean(),(ar[:,6]==who).mean(),*(q==who[:,None]).mean(0)))
    n = len(d['a'])
    print('\nExploratory compensation',int(d['age']),'n',n)
    print('arm cancellation fraction-shrinks any-positive opening-cancel immediate later same-role median-held-RMS median-total-RMS identify-largest-offset by pulse, actual size, weight, power, alternative, early shape, early raw alignment')
    for i,arm in enumerate(d['arms']):
        print_row(i,arm)
    a = list(d['arms'])
    for group in (('J','K'),('D',)):
        if not all('z'+k in a for k in group):
            continue
        ix = [a.index(k) for k in group]
        sham = [a.index('z'+k) for k in group]
        name = ''.join(group)
        for key in ('a','prob','lag0','lag1'):
            show(name+' '+key+' cancellation over sign sham',
                 mean((d[key][:,ix,0]-d[key][:,sham,0]).mean(1)))
        show(name+' immediate minus delayed',mean((d['lag0'][:,ix,0]-d['lag1'][:,ix,0]).mean(1)))
        q,b = d['a'][:,ix,:],d['pulse'][:,ix,:]
        who,j = q[:,:,4],b[:,:,4]
        show(name+' exact most offset on real contexts',mean((who==j).mean(1)))
        show(name+' pulse vs biggest absolute change',mean(((who==j)*1.-(who==q[:,:,6])).mean(1)))
        good = (q[:,:,5]>0)&(q[:,:,0]>0)
        show(name+' exact offset when actually compensating',ratio(((who==j)&good).sum(1),good.sum(1)))
        for l,tag in enumerate(['raw R','strongest native pulse','runner-up','early shape','early alignment']):
            show(name+' pulse advantage vs '+tag,mean(((who==j)*1.-(who==d['rival'][:,ix,l])).mean(1)))


if __name__=='__main__':
    if sys.argv[1]=='report':
        for fn in sorted(HERE.glob('comp*.npz')):
            print(fn.name)
            summary(data(fn))
    else:
        summary(collect(int(sys.argv[1]),'repeat' in sys.argv,'smoke' in sys.argv))
