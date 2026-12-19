"""Development only. Check signs and magnitudes before choosing prospective forecasts."""
import itertools
import sys
from spec import *
from az import zoo


def audit():
    # On a strictly ordered set, the swap action on permutations is an involution.
    x = np.array(list(itertools.permutations(range(6))))/10
    x = np.column_stack((x,np.tile([-1.,-2.,-3.,-4.],(len(x),1))))
    for q in range(4):
        coin = np.full(len(x),q)
        for m in 'DABCHFLR':
            y = mate(x,m,coin)
            assert np.unique(y,axis=0).shape==x.shape
            np.testing.assert_array_equal(mate(y,m,coin),x)
            k = y.argsort()[:,-2]==x.argsort()[:,-2]
            assert np.all(k == (m in 'DL'))
    print('720 permutations x 8 rules x 4 coins: involution, label transition and injectivity pass')
    # Exactly soluble common-center pair. CE gradients in center and slope.
    rng = np.random.default_rng(DEV)
    a,b = np.abs(rng.normal(size=(2,16384)))
    s = np.sign(a-b)
    for S in [1,5,30,100]:
        e = 1/(1+np.exp(S*abs(a-b)))
        f,g = -S*s*a*e,S*s*b*e
        u = -s*(a-b)*e
        np.testing.assert_allclose(f+g,S*u,atol=2e-13)
        print('isolated S, normal pair/iid, slope pair/iid',S, .5*np.var(f+g)/np.var(f),.5*np.var(u+u)/np.var(u))
    a = np.array([.5, -.6, 1., 3.])
    for i in range(5):
        np.testing.assert_array_equal(zoo.flat(zoo.initialize(i)),field.pack(zoo.checkpoint(i,0)))
    r = zoo.training(zoo.initialize(DEV))[2]
    np.testing.assert_array_equal(rates(),np.fromiter((r.base_lrs[0]*r.lr_lambdas[0](t) for t in range(END)),dtype='f'))
    print('matched all rates and 5 archive initializations')


def recurrent(w,x):
    h,p = field.states(w,x)
    a = p.copy()
    ix = x.argsort(axis=1)[:,-2]
    a[np.arange(len(a)),ix] -= 1.
    g = field.backward(w,h,a)
    r = g.swapaxes(1,2) @ h[:-1].swapaxes(0,1)
    c,j = sites(w)
    score = h[-1] @ w.Wo.T
    return r.reshape(len(x),256),p,score


def ratio(x,y,cols=slice(None)):
    z = x[:,cols]-x[:,cols].mean(0)
    q = y[:,cols]-y[:,cols].mean(0)
    return 2*(z*q).sum() / ((z*z).sum()+(q*q).sum())


def survey(n=4096):
    print('development archive only, repeated cases independent input. recurrent rho all, record row, record self')
    rng = np.random.default_rng(DEV+1)
    for t in (0,1024,2048,4096,8192,16384,65536,262144,END):
        obs=[]
        for i in range(5):
            w = zoo.checkpoint(i,t*1024)
            c,j = sites(w)
            x = rng.normal(size=(n,10))
            g,p,z = recurrent(w,x)
            coin = rng.integers(4,size=n)
            line = []
            for m in 'ABCHFLR':
                h,pt,zt = recurrent(w,mate(x,m,coin))
                line.append([ratio(g,h),ratio(g,h,slice(c*16,c*16+16)),ratio(g,h,c*17)])
            obs.append(line)
        print(t, '  '.join(f'{m} '+','.join(f'{a:.3f}' for a in line) for m,line in zip('ABCHFLR',np.nanmean(obs,0))))
    print('archive complete')


if __name__=='__main__':
    if sys.argv[1]=='audit': audit()
    if sys.argv[1]=='survey': survey(int(sys.argv[2]))
