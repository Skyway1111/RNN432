"""Exploratory age and coordinate check of the archived phase-wheel observation."""
from wheel import *


def plane(x):
    u,s,_ = np.linalg.svd(x,full_matrices=False)
    z = s[0]*u[:,0]+1j*s[1]*u[:,1]
    d = z[1:8]*np.conj(z[:7])
    steps = np.rad2deg(np.angle(d))
    r = np.mean(np.exp(1j*np.deg2rad(steps)))
    return np.r_[abs(np.rad2deg(np.angle(r))),abs(r),(s[:2]@s[:2])/(s@s),
                 np.sign(np.angle(r))*steps]


def gram_angle(x):
    g = center(x[:8])
    d,u = np.linalg.eigh(g@g.T)
    a,b = (u[:,-2:]*np.sqrt(d[-2:])).T
    y = a+1j*b
    m = y[1:]/y[:-1]
    v = np.mean(m/abs(m))
    return np.r_[abs(np.angle(v))*180/np.pi,abs(v),d[-2:].sum()/d.sum(),np.sqrt(d[-2]/d[-1])]


def describe(v,x,q):
    a,r,o = weights(v)
    h = prefix(x,a,r)
    H,T,_ = suffix(h,x,a,r,o)
    s,_ = scales(T)
    m,u = x.argsort(1)[:,[-1,-2]].T
    mx = center(I[m]).T@T/safe(s)
    s2 = center(I[u]).T@T/safe(s)
    lead = center(I[x[:,:8].argmax(1)]).T@h/safe(scales(h)[0])
    W = o*s
    np.testing.assert_allclose(gram_angle(W),wheel(W),atol=1e-8)
    return [wheel(t) for t in (W,mx,s2,lead,q)]


def old(quick):
    rng = np.random.default_rng(1896310)
    n = 2048 if quick else 65536
    cal = rng.normal(size=(n//2,10))
    x,eta = rng.standard_normal((n,10)),rng.standard_normal((n,16))
    with np.load('data/models.npz') as z:
        for name in ('example','s0','s1','s2','s3','s4'):
            v = np.concatenate([z[name+'.'+s].ravel() for s in ('Wi','Wh','Wo')]).astype(float)
            a,r,o = weights(v)
            h = prefix(x,a,r)
            t = suffix(h,x,a,r,o)[1]
            sd,_ = scales(t)
            sm,_ = scales(prefix(cal,a,r))
            u = perturbed(h,x,a,r,o,eta*sm*.10)
            q = susceptibility(u,eta)
            print(name,'old positions, angular mean resultant energy and signed steps')
            for tag,b in [('original10',o),('center10',center(o)),('std10',center(o)*sd),
                         ('raw8',o[:8]),('center8',center(o[:8])),('std8',center(o[:8])*sd),
                         ('Q',center(q[:8]))]:
                if name=='s2' or tag in ('original10','std8','Q'):
                    print(tag,plane(b).round(3))
            print('summary O M S prefix-max Q')
            print(np.array(describe(v,x,q)).round(3))
            j = x.argmax(1)<8
            old = (x.argsort(1)[:,-2]<8)
            for tag,k in [('LL',j&old),('record',~j&old)]:
                qk = susceptibility(u[:,k],eta[k])
                print(tag,k.sum(),'Q angle',wheel(qk).round(3))
    with np.load('data/checkpoints.npz') as z:
        for i in (2,) if quick else range(5):
            print('age s',i,'O, M10, runner10, M8, Q pairs = mean angle and resultant')
            for t in (2**k for k in range(10,21)):
                v = np.concatenate([z[f's{i}.{1024*t}.'+s].ravel() for s in ('Wi','Wh','Wo')]).astype(float)
                a,r,o = weights(v)
                h = prefix(x,a,r)
                sm,_ = scales(prefix(cal,a,r))
                c = perturbed(h,x,a,r,o,eta*sm*.10)
                q = susceptibility(c,eta)
                vals = np.array(describe(v,x,q))
                print(t,vals[:,:2].ravel().round(3))


if __name__=='__main__':
    old(sys.argv[1]=='quick')
