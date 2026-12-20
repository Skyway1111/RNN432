"""Direct all-real-line audit by affine inequalities with infinite exterior bounds."""
import sys
from verify import direct
from report import data
from study import *

def winners(a,b,o):
    assert np.all(a!=0)
    roots=-b/a
    q=np.sort(roots,axis=1)
    lo=np.column_stack([np.full(len(b),-np.inf),q])
    hi=np.column_stack([q,np.full(len(b),np.inf)])
    active=np.where(a>0,roots[:,None]<=lo[:,:,None],roots[:,None]>=hi[:,:,None])
    u=(active*b[:,None])@o.T
    v=(active*a)@o.T
    for t in range(len(o)):
        e=u[:,:,t,None]-u
        f=v[:,:,t,None]-v
        bad=(f==0)&((e<0)|((e==0)&(np.arange(len(o))<t)))
        c=np.divide(-e,f,out=np.zeros_like(f),where=f!=0)
        l=np.maximum(lo,np.max(c,axis=2,initial=-np.inf,where=f>0))
        h=np.minimum(hi,np.min(c,axis=2,initial=np.inf,where=f<0))
        h=np.where(bad.any(2),l,np.maximum(l,h))
        yield (h>l).any(1),(ndtr(h)-ndtr(l)).sum(1)

def check(count):
    z=data(0,'live')
    ref=data(0,'outside')['scores'][:count,2]
    values=[]
    for i in range(count):
        w=raw(0)[0][i,0].astype(float)
        x=draw(0,i,3,4096)
        old=winners(*direct(w,x,16))
        new=winners(*direct(w+z['delta'][i],x,16))
        # A new winner absent everywhere before implies a switch at every x it now wins.
        v=sum((~seen)*p for (seen,_),(_,p) in zip(old,new))
        values.append(v.mean())
    print('Unbounded real-line inequalities, 4096 rows per start, n, absent share, max discrepancy',
          count,sum(values)/z['metrics'][:count,0,2].sum(),max(abs(values-ref)))
    np.testing.assert_allclose(values,ref,atol=1.e-10,rtol=0)

if __name__=='__main__': check(int(sys.argv[1]))
