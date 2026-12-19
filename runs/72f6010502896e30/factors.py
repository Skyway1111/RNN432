"""Cross the interval solver with independent or deliberately placed contexts."""
from scipy.special import ndtri,ndtr
from time import process_time
import sys
import closure
import points
from study import *

LEVELS=(0,3,8)
def randomlines(seed,k):
    n=110<<k
    h=4.5
    upper=ndtr(h)
    u=rng(*seed).uniform(size=(n,10))
    z=u.argsort(1)
    i=np.arange(n)
    last=z[:,-3:].max(1)
    a=np.where(z[:,-1]==last,z[:,-2],z[:,-1])
    b=np.where(z[:,-3]==last,z[:,-2],z[:,-3])
    f=u[i,z[:,-4]]
    u[i,last]=f
    lo=u[i,b];hi=u[i,a]
    assert np.all((hi>lo)&(lo>f)&(a<last)&(b<last))
    v=np.column_stack([lo-f,hi-lo,1.-hi])/(1.-f[:,None])
    x=ndtri(u*upper)
    return np.column_stack([x,a,b,last,np.full(n,h),1./((1.-f)*upper),np.full((n,3),1./n),v]).astype('f')

def predict(g,dev):
    group=load(OUT/f'forecast{g}.npz')
    w=panel(g,dev)[:min(48,len(group['W']))]
    np.testing.assert_array_equal(group['W'][:len(w)],[sha(v) for v in w])
    t=process_time()
    records=np.empty((len(w),3,9))
    for j,k in enumerate(LEVELS):
        for i,z in enumerate(w):
            b=int(CAPS[k])
            lines=randomlines([2400480 if dev else 2416200,g//2,i,k],k)
            y,c,_=closure.solve(z,lines,b)
            u,r,m=closure.solve(z,lines,closure.FULL,record=True)
            assert r[1]==len(lines)
            bank=points.make(lines,b,k)
            d=points.apply(z.astype('f'),bank)
            mu=m.astype(float).sum(1)
            assert abs(u-mu.mean())<1e-6
            records[i,j]=y,c[0],c[1],d,bank[2],u,r[0],mu.var(ddof=1),np.mean(mu*(1-mu))
    save(OUT/f'outer{g}.npz',records=records)
    print('outer',g,sha(records),round(process_time()-t,2),flush=True)

if __name__=='__main__':
    for g in map(int,sys.argv[2:]):predict(g,sys.argv[1]=='dev')
