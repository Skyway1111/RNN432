"""Rotate only the eight raw prefix tokens, retaining their exact native Gaussian law."""
from bundle import write_archive,read_archive
from primary import *

FIRST_FRESH = 192
STRATEGIES = ('smooth','early','avg','rank2','head','ideal','zero','gridL','gridP','gridVote','zeroP','grid9','roles9','earlyGrid')
SCOPE = ('fixed','bothOld','taskMoved')


def ideal(x):
    # A perfect rank algorithm marginalized over two unseen iid suffix tokens.
    i = np.arange(len(x))
    u,v = x[:,:8].argsort(1)[:,[-1,-2]].T
    p = ndtr(x[i,u])
    y = np.zeros((len(x),10))
    y[i,u],y[i,v] = 2*p*(1-p),ndtr(x[i,v])**2
    y[:,8:] = (1-y.sum(1,keepdims=True))/2
    np.testing.assert_allclose(y.sum(1),1.)
    assert y.min()>-1e-12
    return y


def stimuli(dev):
    g = np.random.default_rng(1899830 if dev else 1896500)
    x = g.normal(size=(4096,10))
    t = g.normal(size=(4096,8))
    n = len(x)
    xx = np.tile(x,(2,1))
    xx[:,:8] = xx[:,:8]*np.sqrt(.99)+.1*np.vstack((t,-t))
    np.testing.assert_array_equal(xx[:n,8:],xx[n:,8:])
    y = xx.argsort(1)[:,-2].reshape(2,n)
    return xx,y,ideal(xx),stimulus(1899971 if dev else CALIBRATION)[0]


def smooth(v,x,cal):
    a,r,o = weights(v.astype(float))
    h = prefix(x,a,r)
    z = suffix(h,x,a,r,o)[-1] if x.shape[1]==10 else None
    o = center(o)
    hc = prefix(cal,a,r)
    m,t,p = suffix(hc,cal,a,r,o)
    sd = scales(hc)[0]
    s = scales(t)[0]
    g,k = m>0,t>0
    L = gates(o,r,sd,g,k)[0]
    tau = max(norm(L)*EPS*np.sqrt(.6)/np.pi,.05)
    q = soft(p,r,o,sd,g,k,EPS,tau)
    return z,h,safe(sd),q,L,o*s,(a,r,o),tau


def count(u,v,y,score):
    n = len(u)
    i = np.arange(n)
    d = score[i,u]-score[i,v]
    a = score==score.max(1,keepdims=True)
    b = score==score.min(1,keepdims=True)
    pos = a[i,u]/a.sum(1)
    neg = b[i,v]/b.sum(1)
    return [n,(d>0).sum()+.5*(d==0).sum(),pos.sum()+neg.sum(),(pos*neg).sum(),
            ((u!=y[0])*pos+(v!=y[1])*neg).sum(),(u!=y[0]).sum()+(v!=y[1]).sum()]


def probs(z,tau):
    v = np.exp((z-z.max(1,keepdims=True))/tau)
    return v/v.sum(1,keepdims=True)


def roles9(x):
    # Equal node count to a three-point Gaussian rule. Each piece uses its conditional mean.
    l,u = np.sort(x[:,:8],axis=1)[:,[-2,-1]].T
    a,c = ndtr(l),ndtr(-u)
    b = 1-a-c
    assert b.min()>0
    f,g = np.exp(-.5*l*l)/np.sqrt(2*np.pi),np.exp(-.5*u*u)/np.sqrt(2*np.pi)
    t = np.stack([-f/a,(f-g)/b,g/c],0)
    assert (t[0]<l).all() and (l<t[1]).all() and (t[1]<u).all() and (u<t[2]).all()
    return [(v[:,None],p[:,None]) for v,p in zip(t,(a,b,c))]


def integrate(h,params,tau,rule):
    a,r,o = params
    base = h@r.T
    p = np.zeros((len(h),10))
    for x,q in rule:
        h9 = np.maximum(base+x*a,0.)@r.T
        for z,s in rule:
            p += (q*s)*probs(np.maximum(h9+z*a,0.)@o.T,tau)
    np.testing.assert_allclose(p.sum(1),1.)
    return p


def test(v,earlier,panel):
    x,y,oracle,cal = panel
    n = len(y[0])
    z,h,sd,q,L,O,params,tau = smooth(v,x,cal)
    a,r,o = params
    u,w = z.argmax(1).reshape(2,n)
    gap = u!=w
    use = np.flatnonzero(gap)
    m = len(use)
    rows = np.r_[use,use+n]
    def diff(a):
        return a[:m]-a[m:]
    d = diff(h[rows])/sd
    early = smooth(earlier,x[rows,:8],cal)
    current = d@q.T
    guess = [current,diff(early[1])/early[2]@early[3].T,d@L.T,current@rank2(q),d@O.T,diff(oracle[rows])]
    # Zero completion and 2x2 Gauss-Hermite integration, applied without the realized suffix.
    h0 = h[rows]@r.T
    zero = np.maximum(np.maximum(h0,0.)@r.T,0.)@o.T
    guess.append(diff(zero))
    logits,softsum,win = np.zeros((3,len(rows),10))
    for t in (-1.,1.):
        n9 = np.maximum(h0+t*a,0.)@r.T
        for s in (-1.,1.):
            z = np.maximum(n9+s*a,0.)@o.T
            logits += z
            softsum += probs(z,tau)
            win += I[z.argmax(1)]
    guess += [diff(k) for k in (logits,softsum,win)]
    grid = [(-np.sqrt(3.),1/6),(0.,2/3),(np.sqrt(3.),1/6)]
    guess += [diff(probs(zero,tau)),diff(integrate(h[rows],params,tau,grid)),
              diff(integrate(h[rows],params,tau,roles9(x[rows]))),
              diff(integrate(early[1],early[6],early[7],[(-1.,.5),(1.,.5)]))]
    assert len(guess)==len(STRATEGIES)
    same = y[0]==y[1]
    def collect(mask):
        i = use[mask[use]]
        a,b = u[i],w[i]
        lag = np.bincount(abs(a-b),minlength=10)
        z = np.array([count(a,b,y[:,i],g[mask[use]]) for g in guess])
        return z,lag
    data = [collect(v) for v in [same,same&(u<8)&(w<8),~same]]
    score,lag = [np.stack(p) for p in zip(*data)]
    assert lag[0].sum()+lag[2].sum()==gap.sum()
    return score,lag


def compute(dev,n):
    if dev:
        def source(k):
            return concat(True,n,k,['w'])['w'][:,:,-1]
        w,mid = map(source,['A2','A1'])
    else:
        w = read_archive(HERE,'weights')['a'][FIRST_FRESH:FIRST_FRESH+n]
        mid = read_archive(HERE,'start')['mid'][FIRST_FRESH:FIRST_FRESH+n]
    st = process_time()
    panel = stimuli(dev)
    print('same target',np.sum(panel[1][0]==panel[1][1]),'of 4096')
    rows = []
    for i,(r,s) in enumerate(zip(w,mid)):
        rows.append([test(u,v,panel) for u,v in zip(r,s)])
        if i%8==7:
            print('through',i+1,'CPU s',process_time()-st)
    score,lag = [np.stack(a).reshape(n,len(KEYS),*a[0].shape) for a in zip(*(t for r in rows for t in r))]
    return dict(score=score,lag=lag)


def describe(score,lag):
    print('All arms. Five lag cosine moments contrasted k1-k4 and assignment in changed pairs.')
    out = Table()
    for t,key in enumerate(SCOPE):
        s = score[:,:,t].sum(1)
        h = lag[:,:,t]
        assert np.all(h.sum(2)==score[:,:,t,0,0])
        y = h@PHASES.T/np.maximum(1,h.sum(-1,keepdims=True))
        print(key,'number of changed choices',h.sum(),'min/model',h.sum(2).min())
        for a in FULL[1:]:
            lim = dict(E=.015,R=.004,P=(-.020,.020),W=(-.025,.025)) if t==0 else {}
            out('  '+a,j(y,a),lim.get(a))
        print('method, sign, exact single, joint, exact wrong')
        for name,z in zip(STRATEGIES,s.transpose(1,0,2)):
            a,b,c,d,e,f = z.sum(0)
            print(name,np.round([b/a,c/(2*a),d/a,e/f],6))
        if t==0:
            out.ratio('smooth assignment',s[:,0,1],s[:,0,0],.78)
            out.ratio('smooth single',s[:,0,2],2*s[:,0,0],.20)
            for k in range(1,len(STRATEGIES)):
                lim = dict(avg=.005,early=.06,ideal=.07).get(STRATEGIES[k])
                out.ratio('assignment gain '+STRATEGIES[k],s[:,0,1]-s[:,k,1],s[:,0,0],lim)
            def v(k):
                return s[:,STRATEGIES.index(k)]
            z = v('roles9')
            out.ratio('roles assignment',z[:,1],z[:,0],.86)
            out.ratio('roles exact',z[:,2],2*z[:,0],.59)
            out.ratio('roles both',z[:,3],z[:,0],.39)
            out.ratio('roles wrong',z[:,4],z[:,5],.62)
            for k,lim in [('grid9',.005),('zeroP',.010)]:
                out.ratio('roles exact gain '+k,z[:,2]-v(k)[:,2],2*z[:,0],lim)
            out.ratio('roles sign gain',z[:,1]-v('grid9')[:,1],z[:,0],.01)
            out.ratio('earlier exact vs ideal',v('earlyGrid')[:,2]-v('ideal')[:,2],2*z[:,0],.03)
            for a in FULL:
                r = score[:,ix(a),0,STRATEGIES.index('roles9')].sum(1)
                out.ratio('roles one '+a,r[:,2],2*r[:,0])
                out.ratio('roles wrong '+a,r[:,4],r[:,5])
    v = [r[-1] for r in out.records if r[-1] is not None]
    print('supplement pointwise bounds',sum(v),'of',len(v))


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='audit':
        d = read_archive(HERE,'natural')
    else:
        assert mode in ('dev','held')
        n = int(sys.argv[2])
        d = compute(mode=='dev',n)
        if mode=='held' and n==N-FIRST_FRESH:
            write_archive(HERE,'natural',**d)
    describe(**d)
