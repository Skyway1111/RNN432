import sys; from pathlib import Path; H=Path(__file__).parent; sys.path.insert(0,str(H)); import numpy as np, torch as th, traits as T
T.DEV="cpu"; z=np.load(H/"data/shake.npz"); B=np.load(H/"data/compass.npy"); B/=np.linalg.norm(B,axis=1,keepdims=True); W=z["S"][:,0]
G={}
for s in (1,2,3):
    w=th.tensor(W,requires_grad=True); v=T.traits(w,s)
    for k,q in v.items(): G[k]=G.get(k,0)+th.autograd.grad(q.sum(),w,retain_graph=True)[0].numpy().astype(float)
u=G["lower loss"]/np.linalg.norm(G["lower loss"],axis=1,keepdims=True); np.set_printoptions(precision=2,suppress=True,linewidth=150)
print("cosine of each network's direction to wealth with each trait's direction (chance is about +-.10 at 95%)"); print(f"{'':32s} networks 0..7                                     mean   same sign")
for k,g in G.items():
    g=g/np.linalg.norm(g,axis=1,keepdims=True); c=(g*B).sum(1); print(f"{k:32s} {c}   {c.mean():+.2f}   {max((c>0).sum(),(c<0).sum())}/8")
A=np.stack([(lambda q:q/np.linalg.norm(q,axis=1,keepdims=True))(g) for g in G.values()],1); e=[]
for n in range(8): q,_=np.linalg.qr(A[n].T); e.append(((q.T@B[n])**2).sum())
print("share of each direction explained by all nine traits together",np.array(e),"chance about",round(9/432,2))
a,R=W[:,:16],W[:,16:272].reshape(-1,16,16); b=B[:,16:272].reshape(-1,16,16); up=a>0; d=np.arange(16)
print("energy on self loops",(b[:,d,d]**2).sum(1)/(b**2).sum((1,2)),"chance .06"); r=(b**2).sum(2)/(b**2).sum((1,2))[:,None]; c=(b**2).sum(1)/(b**2).sum((1,2))[:,None]; print("largest single receiving neuron's share",r.max(1),"sending",c.max(1),"even split .06")
