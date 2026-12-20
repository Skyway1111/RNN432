"""Additional positive couplings fixed before scoring."""
from moments import thin
import numpy as np

def parity(r,t,same):
    # Kronrod nodes interlace odd-indexed old nodes. Pair old with old or new.
    # Send the one block imbalance through a single cell, then form two products.
    i=np.arange(len(r))%2==1
    j=(np.arange(len(t))%2==1)==same
    h=r[i].sum()-t[j].sum()
    a=np.argmax(r*(i if h>0 else ~i))
    b=np.argmax(t*(~j if h>0 else j))
    z=np.zeros((len(r),len(t)))
    z[a,b]=abs(h)
    u=r-z.sum(1)
    v=t-z.sum(0)
    for p,q in [(i,j),(~i,~j)]:
        z+=np.outer(u*p,v*q)/u[p].sum()
    assert z.min()>=0
    np.testing.assert_allclose(z.sum(0),t,atol=3e-15)
    np.testing.assert_allclose(z.sum(1),r,atol=3e-15)
    return z

def transport(r,t):
    # Cheaper control: exact marginals, maximal positive dependence.
    a=np.r_[0,np.cumsum(r)]
    b=np.r_[0,np.cumsum(t)]
    return np.maximum(0,np.minimum(a[1:,None],b[None,1:])-np.maximum(a[:-1,None],b[None,:-1]))

def add(names,q):
    product=q[names.index('RT'),:405].reshape(5,9,9)
    r=product.sum((0,2))
    t=product.sum((0,1))
    u=product.sum((1,2))
    rules=[]
    for v in [parity(r,t,False),parity(r,t,True),transport(r,t),transport(r,t[::-1])[:,::-1],thin(5),thin(7)]:
        np.testing.assert_allclose(v.sum(0),t,atol=2e-15)
        np.testing.assert_allclose(v.sum(1),r,atol=2e-15)
        rules.append(np.pad((u[:,None,None]*v).ravel(),(0,q.shape[1]-405)))
    return [*names,'opposite','same','ascending','descending','degree5','degree7'],np.vstack([q,*rules])

if __name__=='__main__':
    from experiment import rules
    c,x,names,q=rules()
    names,q=add(names,q)
    for name,v in zip(names[-6:],q[-6:]):
        print(name,np.count_nonzero(v),v.min(),v.max(),v.sum(),v@np.prod(1-x[:,1:]**2,1))
