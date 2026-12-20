"""End-to-end smoke on a synthetic model far from the training distribution."""
import numpy as np
from design import TMP
from blind import stage,path
from score import panel
j=990
w=np.random.default_rng(5649105).normal(size=432)*.18
stage(j,65536,w)
try:
    for p in range(2):
        ans=panel(j,65536,p,w,audit_all=True)
        print('synthetic audit',ans[5][:,[1,2,7]].sum(0))
finally:
    for p in range(2): path(j,65536,p).unlink()
