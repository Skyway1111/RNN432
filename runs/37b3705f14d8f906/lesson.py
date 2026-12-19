"""Pure triple supervision at input nine."""
import numpy as np
from scipy.special import ndtr
from az.native import F64, INT, kernel


def triple(x):
    out = np.zeros((len(x),10))
    u = np.ascontiguousarray(ndtr(x,dtype=np.float64))
    kernel(__file__, "lesson", (INT,F64,F64), "-march=native")(len(x),u,out)
    return out
