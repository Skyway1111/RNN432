"""Reusable estimator on the frozen layouts. Binary buffers must be trusted local files."""
from pathlib import Path

import numpy as np
from fast import pack, run, h, CAPS


class Prepared:
    def __init__(self, table):
        self.table=table
        mark=4+int(table.view('i')[0])
        if not 8<mark<len(table) or table.view('i')[7]!=1 or table.view('i')[mark+3]!=0:
            raise ValueError("expected early-point and late-integral tables")
        self.parts=table[4:mark],table[mark:]

    @classmethod
    def build(cls,cap,seed):
        if cap not in CAPS: raise ValueError("use a native hybrid cap")
        early,late=map(pack,h.layout(cap,seed))
        return cls(np.concatenate([np.array([len(early),0,0,0],'i').view('f'),early,late]))

    @classmethod
    def load(cls,path):
        return cls(np.fromfile(Path(path),dtype='f'))

    def save(self,path):
        self.table.tofile(Path(path))

    def __call__(self,w):
        w=np.ascontiguousarray(w,dtype=float)
        if w.shape!=(432,) or not np.isfinite(w).all(): raise ValueError("expected 432 finite weights")
        _,z,_=run(w,*self.parts)
        value,price=h.combine(*z)
        return float(value),int(price)
