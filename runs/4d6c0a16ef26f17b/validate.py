"""Audit helpers. Imported only by synthetic checks and after the blind forecast is pinned."""
import numpy as np
from design import D,F64,INT,FLAGS,kernel
FIELDS = ('mass','union','miss','actual','predicted','sameWrong','rangeBound','unresolved','unsound',
          'segments','cert','winner','native','badflag','pieces','mask9')


def intervals(w,x,d,i):
    fn = kernel(D/'intervals.cpp','integrate',(INT,INT,F64,F64,F64,F64),*FLAGS)
    out = np.zeros((len(x),len(FIELDS)))
    fn(len(x),i,w,d,x,out)
    assert np.isfinite(out).all()
    assert np.abs(out[:,0]-1).max()<1.e-11
    assert np.all(out[:,[11,12]]>=0)
    assert np.sum((out[:,11]!=out[:,12]) & (out[:,10]==1))==0
    assert np.amax(out[:,8])<1.e-9
    assert np.amax(np.diff(out[:,[2,7,6,1]],axis=1)*-1)<1.e-9
    return out
