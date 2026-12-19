from ctypes import c_double, c_long
from functools import cache
import numpy as np
from az.native import kernel, INT, F64, I32

@cache
def native():
    return kernel(__file__, "sweep", (INT,c_double,F64,F64,F64,F64,I32,c_long,F64),
                  "-march=native", "-mprefer-vector-width=512", "-fno-math-errno")


def sweep(w,x,idx,high=8.,limit=2**48):
    a,r,o = (np.ascontiguousarray(v.T,np.float64) for v in w)
    if (a.shape,r.shape,o.shape) != ((16,),(16,16),(16,10)):
        raise ValueError("expected a 16 x 10 biasless ReLU RNN")
    if x.shape != (len(x),10) or idx.shape != (len(x),3) or np.any((idx<0)|(idx>=10)) or np.any(idx[:,2]<2):
        raise ValueError("invalid positions or input layout")
    out = np.zeros((len(x),8))
    native()(len(x),high,a,r,o,np.ascontiguousarray(x,np.float64),
             np.ascontiguousarray(idx,np.int32),int(limit),out)
    return out
