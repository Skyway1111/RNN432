"""Direct Gaussian integration at native states. Split at actual margins and the sampling wedge."""
from check import rule
from experiment import *


def moments(w, k, pin, n=10, nr=28):
    a, d = w[:2], w[8:]-w[6:8]
    p = np.sign(a[k])
    h = np.maximum(p*a,0)
    c = w[2:6].reshape(2,2)@h
    diag, width = p*np.pi/4, np.pi/64
    knots = np.sort(np.r_[-np.pi/2,diag-width,diag,diag+width,np.arctan(-c/a),np.pi/2])
    panels = []
    for l, r in zip(knots[:-1],knots[1:]):
        mid = (l+r)/2
        active = c*np.cos(mid)+a*np.sin(mid)>0
        if l==r or not active[k]:
            continue
        b, e = (d*active)@np.stack([a,c]).T
        norm = np.hypot(b,e)
        root = np.arctan2(-e,b)
        cuts = np.r_[0.,.25,1.,4.,16.,64.,256.,1024.]/max(norm,1.)
        offsets = np.r_[-cuts[1:],cuts]
        roots = root+np.pi*np.arange(-2,3)[:,None]+offsets
        points = np.sort(np.r_[l,r,roots[(roots>l)&(roots<r)]])
        panels.extend(zip(points[:-1],points[1:]))
    if not panels:
        return np.zeros(12)
    lo, hi = np.array(panels).T
    x, weight = rule(n)
    angle = ((hi-lo)[:,None]*x+hi[:,None]+lo[:,None]).ravel()/2
    mass = ((hi-lo)[:,None]*weight).ravel()/(4*np.pi)
    cos, sin = np.cos(angle),np.sin(angle)
    z = np.maximum(0,cos[:,None]*c+sin[:,None]*a)@d
    wedge = (p==pin)&(abs(angle-diag)<width)
    limits = np.minimum(12.,np.array([0.,1.,4.])[:,None]/np.maximum(abs(z),1e-30))
    limits = np.vstack([limits, np.full_like(z,12.)])
    nodes, weights = rule(nr)
    answer = np.zeros(12)
    for i,(left,right) in enumerate(zip(limits[:-1],limits[1:])):
        r = (right-left)[:,None]*(1+nodes)/2+left[:,None]
        measure = weights*r*np.exp(-r*r/2)*((right-left)*mass/2)[:,None]
        t = np.sign(sin-p*cos)
        prob = expit((z*t)[:,None]*r)
        deriv = (d[k]*h[k]*cos)[:,None]*r
        f = (t[:,None]*prob)*deriv
        H = prob*(1-prob)*deriv*deriv
        for j,u in enumerate([f,H]):
            raw = np.column_stack([(measure*u).sum(1),(measure*u*u).sum(1)])
            x = answer[6*j:6*j+6]
            x[:2] += raw.sum(0)
            x[2:4] += raw[wedge].sum(0)
            if i<2:
                x[4+i] = raw[:,1].sum()
    return answer


def fractions(z):
    out = []
    for m in np.split(z,2,axis=-1):
        mean, raw, inside, q, x, y = np.moveaxis(m,-1,0)
        out += [q/raw,(q-64.*inside**2)/(raw-mean**2),x/raw,(x+y)/raw]
    return np.stack(out,-1)


def diagnostic(meta, z, n=384):
    first = meta['state'][:n,0,None]
    states = np.concatenate([first,z['probe'][:n,:,0]],axis=1)
    def evaluate(i, dense=False):
        k = meta['k'][i]
        sign = np.sign(first[i,0,k])
        return np.stack([moments(w,k,sign,18,52) if dense else moments(w,k,sign) for w in states[i]])
    check = np.stack([evaluate(i,True) for i in range(min(n,8))])
    out = np.stack([evaluate(i) for i in range(n)])
    assert np.isfinite(out).all()
    gap = np.max(abs(fractions(out[:len(check)])-fractions(check)),axis=(0,1))
    print('N covariance diagnostics. Max fraction error vs 18,52 on first',len(check),'starts',gap)
    print('Max first two vs denser',np.max(abs(out[:len(check)]-check)/(1.+abs(check)),axis=(0,1))[:2])
    assert gap.max()<1.e-4
    return out


def location(meta,n=384):
    # At the prefix only, compare the two local counterfactuals against each other.
    from check import gradient
    rows = []
    for i in range(n):
        w, m, v = meta['state'][i]
        k = meta['k'][i]
        j, K, C = 1-k, 2+3*k, 3+k
        rho = w[j]/w[k]
        if rho<=0.:
            continue
        rng = np.random.default_rng(0)
        rng.bit_generator.state = json.loads(str(meta['rng'][i]))
        g = gradient(w, rng.standard_normal((2,BS)))
        error = abs(g[:,K]*rho-g[:,C]).max()
        batch = g.mean(0)
        sv = np.sqrt(v/(1-.999**CUT))+1.e-8
        expected = rho*sv[K]/sv[C]
        s1 = np.sqrt((.999*v+.001*batch**2)/(1-.999**(CUT+1)))+1.e-8
        actual = rho*s1[K]/s1[C]
        lr = .04/np.sqrt(2)*.5*.01**(2*CUT/2**20)
        w1 = (1.-.001*lr)*w-lr*(.9*m+.1*batch)/s1
        rows.append((rho,expected,rho*expected,actual,max(0.,w1[j]/w1[k])*actual,error))
    return np.array(rows)


def local_step(meta,n=384):
    # Generate the same first full-size chunk, including its auxiliary stream.
    train, lib, table = build()
    modes = np.array(FULL,np.int32)
    rows = []
    for i in range(n):
        state = meta['state'][i]
        k = int(meta['k'][i])
        K, C = 2+3*k, 3+k
        rng = np.random.default_rng(0)
        rng.bit_generator.state = json.loads(str(meta['rng'][i]))
        data = rng.standard_normal((BLOCK,2,BS))
        aux = np.random.default_rng(int(meta['seed'][i])+5100000)
        cuts, near, extra, z = draws(lib,np.sign(state[0,k]),data,aux)
        work = np.tile(state,(len(modes),2,1,1))
        events = np.full((len(modes),7),END+1,np.int32)
        stats = np.zeros((len(modes),12))
        lib.run(train,CUT,1,len(modes),k,modes,data[:1],cuts[:2],
                near[:,:BS].copy(),extra[:,:16*cuts[1]].copy(),z[:1],table,
                work,events,stats,np.empty(1),np.zeros(2))
        w = work[:,0]
        np.testing.assert_array_equal(work[:,0],work[:,1])
        np.testing.assert_array_equal(w[:13,2],np.broadcast_to(w[0,2],(13,10)))
        imp = w[:5,:2,K]-w[1,:2,K]
        assert abs(imp[2]+imp[4]).max()<1.e-12 and abs(imp[3]-np.sqrt(4.2)*imp[2]).max()<1.e-12
        other = np.arange(10)!=K
        assert (w[:7,:,:][:,:,other]==w[0][:,other]).all()
        ratio = max(0.,state[0,1-k]/state[0,k])
        s = np.sqrt(w[0,2]/(1-.999**(CUT+1)))+1.e-8
        local = w[8,0,C]-w[0,0,C]
        predicted = (w[1,0,K]-w[0,0,K])*ratio*s[K]/s[C]
        err = abs(local-predicted) if ratio else np.nan
        rows.append([*abs(imp[2]+imp[4]),*abs(imp[3]-np.sqrt(4.2)*imp[2]),err,
                     abs(imp[2,0]),abs(imp[3,0])])
    return np.array(rows)
