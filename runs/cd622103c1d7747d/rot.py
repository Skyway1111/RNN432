from common import *
from line import *
import time

names=[f'rot{i}{c}' for i in (0,1,2) for c in ('g++','clang++')]+['affine']
methods=[fn(n,'physical',[P,I,P,I,P,I,I,P,P,P]) for n in names]
w=panel(2340000)[0,:16].copy()
rng=STREAM(2340400)
for m,plan in [(16,rule((.06,.22,.68),(.03,.16,.68),.02,.01,0,0,1,0)),(72,rule())]:
    g=layout(m,2340401,m>=24)
    t=np.empty((len(methods),12))
    p=np.empty((len(methods),len(w)))
    for r in range(t.shape[1]):
        for i in rng.permutation(len(methods)):
            c=np.zeros((len(w),len(COUNTERS)),np.int32)
            args=w.ctypes.data,len(w),g.ctypes.data,len(g),plan.ctypes.data,1<<30,0,c.ctypes.data,p[i].ctypes.data,None
            t0=time.perf_counter_ns()
            methods[i](*args)
            t[i,r]=(time.perf_counter_ns()-t0)/len(w)/len(g)
    for name,x,y in zip(names,t,p):
        print(m,name,np.round(np.quantile(x,[.1,.5,.9]),2),'ns/face', np.max(abs(y-p[0])))
