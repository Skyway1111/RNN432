from az.native import INT,F64,kernel
from scipy.special import ndtr,ndtri
import numpy as np

def project(x,degree=None):
    m,n=x.shape
    degree=n if degree is None else degree
    assert 3<=n<=16 and 1<=degree<=n
    u=np.ascontiguousarray(ndtr(x.astype(float)))
    out=np.empty((m,2,degree,n))
    kernel(__file__,'project',(INT,INT,INT,F64,F64))(m,n,degree,u,out)
    return out[:,0],out[:,1]
if __name__=='__main__':
    from posterior import raw,sums,pure
    from orders import split
    from time import process_time
    for n in range(3,12):
        x=np.random.default_rng(862210+n).normal(size=(120,n))
        f,d=project(x)
        truth=split(x).swapaxes(0,1)
        ref=pure(raw(ndtr(x)))
        print(n,abs(f-truth).max(),abs(d[:,1:]-ref).max())
        np.testing.assert_allclose(f,truth,atol=1e-10,rtol=0)
        np.testing.assert_allclose(d[:,1:],ref,atol=1e-10,rtol=0)
    x=np.random.default_rng(862222).normal(size=(1024,10))
    for k in (2,3,4,10):
        tic=process_time()
        for r in range(100):f,d=project(x,k)
        print('ms/batch',k,(process_time()-tic)*10)
