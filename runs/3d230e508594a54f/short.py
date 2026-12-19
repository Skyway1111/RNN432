"""Post-score check of the negative observed +64 raw fourth contrast."""
import sys
import numpy as np

from common import B,CUT,cohort,take,tiny,rng,rates,stack,paired,load,save,digest,time
from redraw import library,conditional
from audit import numpy_gradient
from law import frozen,parameters,coefficients
from behavior import stat


def rerun(row,reps,probe=False):
    # Each randomized arm has its complement. Same W, events and masks under both dynamics.
    seed,k,p = row['seed'],row['k'],row['p']
    w = row['state'][0]
    sites,sgn,m,v,d,lam = parameters(row)
    n = 64*reps
    extract,marked = library()
    xy = rng(seed,101).standard_normal((n,2,B))
    idx,cuts = np.empty(n*B,np.int32),np.empty(n+1,np.int32)
    size = extract(n,p,xy,cuts,idx)
    idx = idx[:size]
    original = np.stack([xy.ravel()[idx],xy.ravel()[idx+B]])
    fresh = conditional(p,rng(seed,102),size)
    pair = np.vstack([original,fresh])
    gen = rng(seed,103)
    coin = np.repeat(gen.integers(2,size=n),np.diff(cuts))
    event = gen.integers(2,size=size)
    bits = (1+coin+4+4*event).astype(np.int32) # bit 0/1 is one Coin arm, bit 2/3 one Event arm
    cfg = np.array([[1,3],[2,3],[4,3],[8,3]],np.int32)
    states = np.tile(row['state'],(reps,4,1,1))
    path = np.empty((64,4,10))
    for i in range(reps):
        t = i*64
        marked(tiny._kernel(),CUT,64,4,k,cfg,xy[t:],cuts[t:],bits,pair,size,states[i],path)
    moving = (states[:,:,0]-w)[:,:,sites]*sgn
    g = np.empty((n,10))
    frozen()(n,w,xy,g)
    g = g[:,sites]*sgn
    change = (numpy_gradient(w,fresh)[:,sites[0]]-numpy_gradient(w,original)[:,sites[0]])/B
    batch = idx//(2*B)
    t = np.arange(64)
    eta = rates(CUT+t)
    coeff = .1*(eta@np.where(t[:,None]>=t,.9**(t[:,None]-t),0))
    base = np.repeat(g[:,None],4,1)
    for h,code in enumerate(cfg[:,0]):
        base[:,h,0] += np.bincount(batch,change*((bits&code)>0),minlength=n)
    inc = np.einsum('i,jikl->jkl',coeff,base.reshape(reps,64,4,3))
    fixed = -(inc+(eta@(.9**(t+1)))*m)/d-.001*eta.sum()*w[sites]*sgn
    if probe:
        # Rebuild all 64 full batches for every arm; convolve by the momentum recursion.
        native = numpy_gradient(w,xy[:64].transpose(1,0,2).reshape(2,-1)).reshape(64,B,10).mean(1)
        ref = []
        for j,code in enumerate(cfg[:,0]):
            x = xy[:64].copy()
            keep = (bits[:cuts[64]]&code)>0
            ix = idx[:cuts[64]][keep]
            x.ravel()[ix] = fresh[0,:cuts[64]][keep]
            x.ravel()[ix+B] = fresh[1,:cuts[64]][keep]
            q = numpy_gradient(w,x.transpose(1,0,2).reshape(2,-1)).reshape(64,B,10).mean(1)
            h = native.copy()
            h[:,sites[0]] = q[:,sites[0]]
            r,vel = np.zeros(3),m.copy()
            for rate,grad in zip(eta,h[:,sites]*sgn):
                vel = .9*vel+.1*grad
                r -= rate*(vel/d+.001*w[sites]*sgn)
            ref.append(r)
        print('independent frozen trajectory discrepancy',seed,abs(fixed[0]-ref).max())
        np.testing.assert_allclose(ref,fixed[0],atol=2e-13,rtol=1e-12)
    raw = np.stack([moving,fixed])
    return dict(seed=seed,diff=raw[...,1:]-raw[...,:1]*lam)


def report(z):
    raw = z['diff']
    f = load('polar')
    np.testing.assert_array_equal(f['seed'],z['seed'])
    print('exploratory short replay',len(z['seed']),raw.shape,digest(z))
    a = raw[:,1]
    np.testing.assert_allclose(a[:,:,:2].mean(2),a[:,:,2:].mean(2),rtol=1.e-10,atol=1.e-12)
    print('frozen complements maximum midpoint error',abs(a[:,:,:2].mean(2)-a[:,:,2:].mean(2)).max())
    # Original/fresh interchange within the wedge where the two masks differ
    # swaps these half-differences in law. The common midpoint cancels.
    halves = ((a[:,:,::2]-a[:,:,1::2])*.5)**2
    gap = (halves[:,:,0]-halves[:,:,1]).reshape(-1,2)
    np.testing.assert_allclose(gap,((a[:,:,:2]**2).mean(2)-(a[:,:,2:]**2).mean(2)).reshape(-1,2),atol=1.e-14)
    gen = rng(1940000,104)
    sample = []
    for i in range(100):
        sign = 2.*gen.integers(2,size=(100,len(gap)),dtype=np.int8)-1.
        sample.append(sign@gap)
    sim = np.concatenate(sample)
    print('frozen second, episode randomization two-sided p, 10000 draws',
          (1+(abs(sim)>=abs(gap.sum(0))).sum(0))/10001)
    for j in range(2):
        fourth = coefficients(64)[1]*f['fourth'][:,j]
        for power in [2,4]:
            vals = raw[...,j]**power
            delta = vals[...,:2].mean(-1)-vals[...,2:].mean(-1)
            y = delta.mean(2)
            den = vals[:,0,:,2:].mean((1,2))
            print('AC'[j],power,'moving and frozen gap, frozen target, moving Event power, MC SE across replicas',
                  y.mean(0),fourth.mean() if power==4 else 0,den.mean(),delta.mean(0).std(1,ddof=1)/np.sqrt(raw.shape[2]))
            stat('moving gap / moving Event power',y[:,0],den)
            if power==4:
                stat('moving gap / frozen law',y[:,0],fourth)
                stat('matched frozen gap / law',y[:,1],fourth)
                stat('moving gap with frozen control / law',y[:,0]-y[:,1]+fourth,fourth)


if __name__=='__main__':
    if len(sys.argv)>1:
        n,reps = map(int,sys.argv[1:])
        meta = cohort(n)
        library()
        frozen()
        t = time.process_time()
        z = stack(list(paired(lambda i:rerun(take(meta,i),reps),range(n))))
        print('CPU in acquisition',time.process_time()-t)
        if n==384:
            save('short',z)
            report(z)
    else:
        z = load('short')
        meta = cohort(len(z['seed']))
        for i in [0,193,383]:
            test = rerun(take(meta,i),z['diff'].shape[2],True)
            np.testing.assert_array_equal(test['diff'],z['diff'][i])
        print('exploratory short trajectories repeat exactly')
        report(z)
