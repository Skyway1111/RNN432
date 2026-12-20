"""Conditional expectation over last Gaussian. Rows matched on all earlier inputs."""
import ctypes as C
from scipy.special import ndtr
from common import *

KEYS='G A B Glo Gmid Ghi Alo Amid Ahi'.split()
PAIR='switch leaders last other gain loss wrong Gleaders Glast Gother'.split()
array=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
native=C.CDLL(str(CACHE/'score.so')).score
native.argtypes=[C.c_int,C.c_int]+[array]*5
native.restype=None

def panel(x):
    a=x.argsort(axis=1,kind='stable')[:,[-1,-2]]
    m,s=np.take_along_axis(x,a,axis=1).T
    return np.ascontiguousarray(np.column_stack((a,s,m,ndtr(s)-ndtr(-m))))

def scores(w,x,detail=False):
    assert x.ndim==2 and x.shape[1]==9 and w.ndim==2 and w.shape[1]==432
    shape=len(w),len(x)
    params=np.empty((len(w),176))
    final=np.empty((*shape,16))
    for j,model in enumerate(w):
        a,r,o=unpack(model)
        h=x[:,:1]*a
        np.maximum(h,0,out=h)
        for token in x.T[1:]:
            y=h@r.T
            y+=token[:,None]*a
            np.maximum(y,0,out=h)
        params[j]=np.r_[a,o.T.ravel()]
        np.matmul(h,r.T,out=final[j])
    out=np.zeros((*shape,len(KEYS)))
    pair=np.zeros((len(w)//2,len(x),len(PAIR)))
    native(len(x),len(w),panel(x),params,final,out,pair)
    if detail: return out,pair
    y,z=out.mean(1),pair.mean(1)
    v=y[:len(z)*2:2]-y[1::2]
    assert np.isfinite(y).all() and np.isfinite(z).all()
    np.testing.assert_allclose(y[:,:2],y[:,3:].reshape(len(w),2,3).sum(-1),atol=1.e-12)
    np.testing.assert_allclose(z[:,0],z[:,1:4].sum(1),atol=1.e-12)
    np.testing.assert_allclose(z[:,0],z[:,4:7].sum(1),atol=1.e-12)
    np.testing.assert_allclose(v[:,1],z[:,4]-z[:,5],atol=1.e-12)
    np.testing.assert_allclose(v[:,0],z[:,7:].sum(1),atol=1.e-12)
    return y,z
