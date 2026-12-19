"""Sharp block upper bounds when only the final gate must depend on leaders alone."""
from report import *
from scipy.special import ndtri
from fractions import Fraction
from certificate import integers

KEEP = (2,5)
RULES = ('native','redraw','mean','two','pulse','maximum','zero')


def contexts(x,u,k):
    rank = (-x[:,:9]).argsort(1).argsort(1)
    low = x[:,:9][rank==k-1]
    d = np.empty((*u.shape[:2],10))
    d[:,:,:9] = np.where(rank[:,None,:]<k,x[:,None,:9],ndtri(u*ndtr(low)[:,None,None]))
    d[:,:,9] = x[:,9,None]
    assert np.all((-d).argsort(2)[:,:,1]==(-x).argsort(1)[:,1,None])
    return d


def intervals(z,o,y):
    i = np.arange(len(y))
    slope = o[y,None]-o
    b = z-z[i,y,None]
    # Relax the closed inequalities by a small, scale-dependent floating-point tolerance.
    b -= 1e-12*(1+abs(z)+abs(z[i,y,None]))
    val = np.divide(b,slope,out=np.zeros_like(b),where=slope!=0)
    lo = np.where(slope>0,val,0).max(1)
    hi = np.where(slope<0,val,np.inf).min(1)
    hi[((slope==0)&(b>0)).any(1)] = -1.
    return lo,hi


def overlap(lo,hi,keep,check=False):
    # All starts before all ends at a tie. Invalid intervals have zero weight.
    valid = (lo<=hi)&keep
    order = np.argsort(np.hstack((lo,hi)),axis=1,kind='stable')
    inc = np.hstack((valid,-valid.astype(int)))
    total = np.take_along_axis(inc,order,axis=1).cumsum(1).max(1)
    if check:
        for i in range(min(len(lo),6)):
            best = max(np.sum((lo[i]<=v)&(v<=hi[i])&valid[i]) for v in lo[i])
            assert total[i]==best
    return total


def witness(d,base,lo,hi,mask):
    begin = np.where(mask,lo,-np.inf)
    end = np.where(mask,hi,np.inf)
    gap = begin.max(1)-end.min(1)
    b = int(gap.argmax())
    if gap[b]<=0:
        return np.full((2,11),np.nan)
    j,k = begin[b].argmax(),end[b].argmin()
    return np.column_stack([d[b,[j,k]],base[b,[j,k]]])


def trial(w,d,check=False):
    n,m,_ = d.shape
    x = d.reshape(-1,10)
    truth = (-x).argsort(1)[:,1]
    a,r,o = w
    gam,u = impulse.pulse(w)
    c = selected(gam,a)[0]
    h = forward(w,x)
    native = (h@o.T).argmax(1)
    amp = h[:,c].copy().reshape(n,m)
    h[:,c] = 0.
    z = h@o.T
    col = o[:,c]
    lo,hi = (q.reshape(n,m) for q in intervals(z,col,native))
    assert (lo<=amp).all() and (amp<=hi).all()
    wrong = (truth!=native).reshape(n,m)
    all_ = np.ones_like(wrong)
    good = ~wrong
    fits = [overlap(lo,hi,mask,check) for mask in (all_,wrong,good)]
    target = [q.reshape(n,m) for q in intervals(z,col,truth)]
    fits.append(overlap(*target,all_,check))
    f = np.stack(fits)
    v = np.array([n*m,wrong.sum(),good.sum(),n*m])
    assert np.all(f.sum(1)<=v)
    q = d[:,0]
    lead = impulse.leaders(q)
    def activate(t):
        return (a[c]*(q[:,9]-t)).clip(0)[:,None]
    settings = [amp,np.roll(amp,1,axis=1),amp.mean(1,keepdims=True),
                activate(impulse.two_inputs(w,lead,c)[-1]),activate(lead.threshold(gam[c])[-1]),
                activate(q[:,:9].max(1).clip(0)),np.zeros((n,1))]
    actual = native.reshape(n,m)
    raw = []
    for name,param in zip(RULES,settings):
        result = (z.reshape(n,m,10)+param[:,:,None]*col).argmax(2)
        matched = result==actual
        counts = np.array([matched.sum(),(matched&wrong).sum(),(matched&good).sum(),
                           (result.ravel()==truth).sum()])
        if name=='native':
            np.testing.assert_array_equal(result,actual)
        if param.shape[1]==1:
            assert (counts<=f.sum(1)).all()
        raw.append(counts)
    proof = np.stack([witness(d,actual,lo,hi,mask) for mask in (all_,wrong,good)])
    return dict(c=c,positive=a[c]>0,total=v,oracle=f.sum(1),test=np.stack(raw),witness=proof)


def exact(w,c,row):
    x,dx = integers(row[:10])
    p,d = integers(w)
    r,o = p[16:272].reshape(16,16),p[272:].reshape(10,16)
    h = np.zeros(16,dtype=object)
    power = 1
    for v in x:
        h = (r@h+p[:16]*(v*power)).clip(0)
        power *= d
    full = o@h
    y = int(row[-1])
    assert full[y]>max(full[j] for j in range(10) if j!=y)
    h[c] = 0
    z = o@h
    lo,hi = Fraction(0),None
    for b in range(10):
        slope = (o[y,c]-o[b,c])*dx*power
        delta = z[b]-z[y]
        if slope>0:
            lo = max(lo,Fraction(delta,slope))
        elif slope<0:
            value = Fraction(delta,slope)
            hi = value if hi is None else min(hi,value)
        else:
            assert delta<=0
    assert hi is None or lo<=hi
    return lo,hi


def verify(z,w):
    for j,k in enumerate(KEEP):
        for u,name in enumerate(('all','wrong','right')):
            gaps = []
            for i,pair in enumerate(z['witness'][:,j,u]):
                if np.isnan(pair).all(): continue
                x = pair[:,:10]
                top = (-x[:,:9]).argsort(1)[:,:k]
                np.testing.assert_array_equal(*top)
                np.testing.assert_array_equal(*np.take_along_axis(x,top,axis=1))
                assert x[0,9]==x[1,9]
                y = (-x).argsort(1)[:,1]
                assert y[0]==y[1]
                if u: assert ((y==pair[:,10])==(u==2)).all()
                lo,hi = [exact(w[i],z['c'][i,j],a) for a in pair]
                assert hi[1] is not None and lo[0]>hi[1]
                gaps.append(float(lo[0]-hi[1]))
            print('exact impossible pairs',k,name,len(gaps),'min exact positive separation',min(gaps,default=None))


def summary(z):
    n = len(z['c'])
    print('Substitute final c only. Shared amplitude per block. n',n)
    for j,k in enumerate(KEEP):
        v,f = z['total'][:,j],z['oracle'][:,j]
        print('kept',k,'totals, oracle feasible counts',v.sum(0),f.sum(0))
        for h,name in enumerate(('native agreement','exact mistakes','preserve correct','correct')):
            show('upper '+name,ratio(f[:,h],v[:,h]))
        show('native correct minus upper bound',ratio(v[:,2]-f[:,3],v[:,0]))
        print('rule, agreement, exact same mistakes, preserve right, change in correct, raw')
        for ix,name in enumerate(RULES):
            q = z['test'][:,j,ix].sum(0)
            print(name,fmt(*(q/v.sum(0))[:3],(q[3]-v[:,2].sum())/v[:,0].sum()),*q)
        for sign in (True,False):
            m = z['positive'][:,j]==sign
            if m.any():
                print('c positive?',sign,m.sum(),'ceilings',fmt(*(f[m].sum(0)/v[m].sum(0))))


def collect(dev=False,repeat=False):
    if dev:
        w = data(CACHE/'dev.npz')['w'][:4,0,-1]
    else:
        w = native_array()[:GROUP if repeat else COUNT,-1]
    rows = []
    n,m = (32,64) if dev else (128,256)
    for i,ww in enumerate(w):
        rng = np.random.default_rng([DEV+2123 if dev else 2176985+int(repeat),i])
        x,u = rng.normal(size=(n,10)),rng.random((n,m,9))
        rows.append(stack([trial(unpack(ww),contexts(x,u,k),i<2) for k in KEEP]))
        if (i+1)%32==0:
            print('starts',i+1,'CPU',round(process_time(),2))
    z = stack(rows)
    verify(z,w)
    if not dev:
        save('interval'+('_repeat' if repeat else ''),rows,keep=np.array(KEEP),methods=np.array(RULES))
    summary(z)


if __name__=='__main__':
    if sys.argv[1]=='report':
        for file in sorted(HERE.glob('interval*.npz')):
            z = data(file)
            verify(z,native_array()[:len(z['c']),-1])
            summary(z)
    else:
        collect('dev' in sys.argv,'repeat' in sys.argv)
