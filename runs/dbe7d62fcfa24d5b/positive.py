"""Exploratory alternate-suffix replication of H with nonnegative coefficients."""
import argparse

from experiment import *
from check import gradient, sectors
from study import save, blocks, merge
from report import Boot, release


@cache
def make():
    with tempfile.TemporaryDirectory() as d:
        file = Path(d)/'thin.so'
        subprocess.run(['g++',*FLAGS,HERE/'positive.cpp','-o',file],check=True)
        lib = ct.CDLL(str(file))
    a = np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    i = np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    lib.thin.argtypes = [ct.c_void_p]+[ct.c_int]*3+[a,i]+[a]*6
    lib.thin.restype = None
    return lib


def independent(meta,xy,extra,u,state):
    w,m,v = meta['state']
    k = int(meta['k'])
    K = 2+3*k
    g = gradient(w,xy)
    phi = np.angle((xy[0]+1j*xy[1])/(w[k]*(1+1j)))
    mask = abs(phi)<np.pi/64
    assert mask.sum()==len(u)
    v2 = .999*v+.001*g.mean(0)**2
    a = gradient(w,extra)[:,K].reshape(-1,16)
    law = 1+3.2*a.var(1)/np.maximum(np.mean(a*a,axis=1),1.e-280)
    h = g.mean(0)
    h[K] = (g[~mask,K].sum()+(a[:,0]*law*(u<1/law)).sum())/BS
    m2 = .9*m+.1*h
    eta = .04/np.sqrt(2)*.5*.01**(2*CUT/2**20)
    w2 = (1-.001*eta)*w-eta*m2/(np.sqrt(v2/(1-.999**(CUT+1)))+1e-8)
    return np.max(abs(np.stack([w2,m2,v2])-state))


def trial(meta,test=False):
    train, lib, table = build()
    seed,k = int(meta['seed']),int(meta['k'])
    native, pool, coin = (np.random.default_rng(seed+c) for c in (4100000,6100000,7100000))
    work = meta['state'].copy()
    p = np.sign(work[0,k])
    trace = np.empty(((END-CUT)//128,10))
    stats = np.zeros(3)
    for t in range(CUT,END,BLOCK):
        xy = native.standard_normal((BLOCK,2,BS))
        cuts,near,extra,z = draws(lib,p,xy,pool)
        u = coin.random(cuts[-1])
        if test:
            selected = extra[:,:cuts[1]*16].copy()
            make().thin(train,t,1,k,xy[:1],cuts[:2],near[:,:BS].copy(),selected,u,work,trace,stats)
            return independent(meta,xy[0],selected,u[:cuts[1]],work)
        make().thin(train,t,BLOCK,k,xy,cuts,near,extra,u,work,trace[(t-CUT)//128:],stats)
    assert np.isfinite(work).all() and np.isfinite(trace).all() and stats[2]<1.e-12
    np.testing.assert_array_equal(trace[-1],work[0])
    grid = sides(trace)
    quality = np.array(sectors(work[0]))
    assert grid[-1]==quality[0]
    return dict(seed=seed,state=work,grid=grid,stats=stats,quality=quality)


def run(root,n):
    build()
    make()
    panel = dict(np.load(root/'panel.npz'))
    checks = [trial(elements(panel,i),True) for i in range(8)]
    print('P+ first update vs independent NumPy max discrepancy on eight states',max(checks),flush=True)
    assert max(checks)<1.e-12 and n%16==0
    with ThreadPoolExecutor(2) as executor:
        for i in range(0,n,16):
            path = root/f'positive-{i:04}.npz'
            if not path.exists():
                tick = time.process_time()
                block = list(executor.map(lambda j:trial(elements(panel,j)),range(i,i+16)))
                save(path,stack(block),tick)
    z = merge(blocks(root,'positive'))
    for i in (0,1):
        v = trial(elements(panel,i))
        for key,x in v.items():
            np.testing.assert_array_equal(z[key][i],x)
    print('P+ first two paths replayed exactly.')
    np.savez_compressed(root/'positive.npz',**z)


def report(root):
    y = dict(np.load(root/'positive.npz'))
    z = dict(np.load(root/'alternate.npz'))
    n = len(y['seed'])
    np.testing.assert_array_equal(y['seed'],z['seed'][:n])
    np.testing.assert_array_equal(y['grid'][:,-1],sides(y['state'][:,0]))
    hit = y['grid'][:,-1]==0
    print('\nPost-primary positive coefficient check, alternate suffix, N',n,'P+ bilateral',hit.sum())
    print('Selected fraction, conditional second-moment identity max normalized error',
          y['stats'][:,0].sum()/y['stats'][:,1].sum(),y['stats'][:,2].max())
    boot = Boot(n)
    for i,key in enumerate(z['names']):
        if key in ('L','R','H','N','F'):
            real = z['grid'][:n,-1,i]==0
            boot.mean('P+ minus '+key+' bilateral',hit*1.-real)
            boot.mean('P+ minus '+key+' first of four',
                      release(y['grid'][:,:,None])[:,0]-release(z['grid'][:n,:,i:i+1])[:,0])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('n',type=int)
    args = p.parse_args()
    run(args.root,args.n)
