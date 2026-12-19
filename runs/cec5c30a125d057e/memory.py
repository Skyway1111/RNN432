"""Release-clock diagnostics. These observations never affect an update."""
import sys
import numpy as np
from model import HERE,AGE,RNG,advance,batches,transplant

T=(0,64,256,512,768,1024,1536,2048)
ARMS=('N','U','Uv','UvGlobal','Um')
BLOCKS=(slice(None),slice(16),slice(16,272),slice(272,None))


def observe(s,n0,u0,r):
    _,m,v=s.astype(float)
    inv=1-.999**(AGE+1024+r)
    memory=.999**r*(n0[2].astype(float)-u0[2])
    # Replay the denominator on exactly the same intervening gradients.
    other=v+memory
    def norm2(x):
        return [(x[b]@x[b]) for b in BLOCKS]
    def speed2(w):
        return norm2(m/(np.sqrt(w/inv)+1e-8))
    assert np.all(other>=0)
    return np.array([[v[b].sum() for b in BLOCKS],norm2(m),speed2(v),speed2(other)])


def sample(native,w,n0,u0,r):
    return np.stack([observe(native if arm=='N' else w[arm],n0,u0 if arm=='U' else n0,r)
                     for arm in ARMS])


def path(i,pilot=False):
    return HERE/'.cache'/f'memory{int(pilot)}_{i}.npy'


def replay(d,i):
    _,n,u=d['before'][i]
    j=d['j'][i]
    w={'N':n.copy(),'U':u.copy()}
    for a in ARMS[2:]:
        w[a]=transplant(u,n,a[1:],j)
    out=[]
    rng=RNG([2448000+i,AGE])
    prev=0
    for r in T:
        if r:
            q=batches(rng,r-prev)
            for a in w:
                advance(w[a],AGE+1024+prev,q)
        out.append(sample(w['N'],w,n,u,r))
        for a in w:
            name=f'{a}:{r}'
            if name in d['names']:
                np.testing.assert_array_equal(w[a][0],d['w'][i,list(d['names']).index(name)])
        prev=r
    return np.stack(out)


def pack(check):
    with np.load(HERE/'raw8192.npz') as f:
        d=dict(f)
    stack=[]
    for i in range(len(d['j'])):
        if i<8:
            stack.append(replay(d,i))
        else:
            stack.append(np.load(path(i)))
    z=np.stack(stack)
    np.testing.assert_array_equal(z[8],replay(d,8))
    if check:
        np.testing.assert_array_equal(z,np.load(HERE/'memory.npy'))
    else:
        np.save(HERE/'memory.npy',z)
    print('Release optimizer audit',z.shape,'replayed from release, first nine starts')


if __name__=='__main__': pack('check' in sys.argv)


def report(b,c):
    z=np.load(HERE/'memory.npy')
    print('\nRelease memory. Rows by r. E = .999^r decay of inherited v, excluding feedback.')
    print('Sums of second moments N,U,Uv,UvGlobal; difference Uv−U, inherited piece, feedback residual.')
    print('Step ratios (U with only initial v replaced on realized U gradients)/U, actual Uv/U, scalar/U, Um/U.')
    # Accumulator convention: optimizer at r contains information up to and including return update r.
    for k,group in enumerate(('all','a','R','O')):
        print('Region',group)
        for j,r in enumerate(T):
            e=.999**r
            v=z[:,j,:,0,k]
            observed=v[:,2]-v[:,1]
            direct=e*(z[:,0,0,0,k]-z[:,0,1,0,k])
            step=z[:,j,:,2,k]
            ratios=np.sqrt(np.column_stack([z[:,j,1,3,k],step[:,2:]])/step[:,1,None])
            values=[e,*v[:,:4].mean(0),observed.mean(),direct.mean(),(observed-direct).mean(),
                    *ratios.mean(0)]
            print(f'{r:4d}',*(f'{x:.6g}' for x in values))
    print('Norm of bias-corrected m divided by denominator. Constant m correction cancels in ratio.')
    for j,r in enumerate(T):
        q=z[:,j,:,2,0]
        direct=np.sqrt(z[:,j,1,3,0]/q[:,1])
        b.emit(f'{r} frozen gradients v reset/U',direct)
        b.emit(f'{r} actual v reset/U',np.sqrt(q[:,2]/q[:,1]))
        b.emit(f'{r} scalar v reset/U',np.sqrt(q[:,3]/q[:,1]))
    for name,m in [('neg',c.neg),('pos',~c.neg)]:
        for j,r in enumerate(T):
            q=z[:,j,:,2,0]
            ratio=np.sqrt(z[:,j,1,3,0]/q[:,1])
            b.emit(f'{r} frozen v ratio {name}',ratio,mask=m)
