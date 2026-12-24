import sys; sys.path.insert(0,sys.argv[1]); import numpy as np
from read import *
np.set_printoptions(precision=2,suppress=True,linewidth=170)
for j in (59,98,108):
    S,acc=load("/tmp/lh/fam",j); W,y=S[:,0],late(acc); X=W-W.mean(0); u,s,v=np.linalg.svd(X,full_matrices=False); e=s**2/(s**2).sum(); z=u*s
    c=np.array([np.corrcoef(z[:,k],y)[0,1] for k in range(432)])
    p=held(W,y); q=z[:,0]/z[:,0].std()
    print(f"\n# {j}  variance share of first modes {e[:6]}  corr with outcome {c[:6]}  best mode {abs(c).argmax()} {c[abs(c).argmax()]:.2f}")
    print("  held-out R2 from the first 1,2,3,5,10,20 modes",[round(r2(y,held(z[:,:k],y)),3) for k in (1,2,3,5,10,20)])
    print("  curved in mode 1 (cubic)",round(r2(y,held(np.c_[q,q**2,q**3],y)),3),"mode 1 histogram",np.histogram(q,12)[0])
    b=abs(c[:20]).argmax(); d=np.sign(c[b])*v[b]
    a,R,O=np.split(d,[16,272]); R=R.reshape(16,16); O=O.reshape(10,16); m=W.mean(0); A0,R0,O0=m[:16],m[16:272].reshape(16,16),m[272:].reshape(10,16)
    pu=a**2+(R**2).sum(1)+(R**2).sum(0)+(O**2).sum(0); o=np.argsort(-pu)[:5]
    print("  units in the best mode",o,"share of (double counted) movement",pu[o]/pu.sum())
    for i in o[:4]: print(f"   unit {i}: input {A0[i]:+.2f} moves {a[i]:+.2f}, self loop {R0[i,i]:+.2f} moves {R[i,i]:+.2f}, |readout| {np.linalg.norm(O0[:,i]):.2f}, readout moves along itself {O[:,i]@O0[:,i]/np.linalg.norm(O0[:,i]):+.2f}, |readout move| {np.linalg.norm(O[:,i]):.2f}")
