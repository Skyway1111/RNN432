import sys,time; sys.path.insert(0,"/tmp/lh"); import numpy as np, cupy as cp; from fast import *
r=np.load("/tmp/lh/ref.npz"); S=cp.asarray(r["before"]); 
for a,b in((0,1),(1,40)):
    pass
S=cp.asarray(r["before"]).copy(); update(S,int(r["t"]),cp.asarray(r["x"][:1])); print("after 1 update, largest relative gap in first moments",float(np.abs(S.get()[:,1]-r["one"][:,1]).max()/np.abs(r["one"][:,1]).max()),"weights",float(np.abs(S.get()[:,0]-r["one"][:,0]).max()))
S=cp.asarray(r["before"]).copy(); update(S,int(r["t"]),cp.asarray(r["x"])); print("after 40, weight gap",float(np.abs(S.get()[:,0]-r["after"][:,0]).max()),"moved",float(np.abs(r["after"][:,0]-r["before"][:,0]).max()),"accuracy",accuracy(S,cp.asarray(r["q"])),"exact trainer",r["acc"])
for K in (1024,4096):
    S=cp.asarray(np.repeat(r["before"],K//4,0)); x=cp.random.standard_normal((16,1024,10),dtype=cp.float32); update(S,3000,x); cp.cuda.Device().synchronize(); t=time.time()
    for k in range(10): update(S,3016+16*k,x)
    cp.cuda.Device().synchronize(); d=(time.time()-t)/160; print(K,"networks",round(d*1e3,2),"ms per update, full race",round(d*24576/60,2),"min")
