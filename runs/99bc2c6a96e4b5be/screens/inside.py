"""Internal, relabeling-invariant features. Training is not rescaling invariant, so raw magnitudes are allowed."""
import sys; sys.path.insert(0,"/tmp/lh"); import numpy as np
from feat import unpack,run,PROBE,Y,families
X=np.random.default_rng(78).standard_normal((1024,10)); Q=X.argsort(1)
def states(w,x):
    a,R,O=unpack(w); h=np.zeros((len(w),len(x),16)); out=[]
    for v in x.T: h=np.maximum(h@R.swapaxes(1,2)+v[None,:,None]*a[:,None],0); out.append(h)
    return np.stack(out,1)                       # model, step, row, unit
def power(M,K=8):
    P=M.copy(); o=[]
    for _ in range(K): o.append(np.trace(P,axis1=1,axis2=2)); P=P@M
    return np.stack(o,1)
def internal(w):
    a,R,O=unpack(w); n=len(w); Oc=O-O.mean(1,keepdims=True); up=(a>0)*1.
    out={}
    mask=lambda s:R*s[:,:,None]*s[:,None,:]
    out["clock (loop spectrum)"]=np.concatenate([power(R),power(mask(up)),power(mask(1-up))],1)
    def lead(M):
        e=np.linalg.eigvals(M); e=np.take_along_axis(e,np.argsort(-abs(e),1),1)[:,:6]; return np.concatenate([abs(e),abs(np.angle(e))],1)
    out["clock (angles)"]=np.concatenate([lead(R),lead(mask(up)),lead(mask(1-up))],1)
    H=states(w,X); on=(H>0).mean(2)
    out["how often units fire"]=np.concatenate([np.sort(on[:,-1],1),np.sort(on[:,4],1),on.mean(2)],1)
    C=H[:,-1]-H[:,-1].mean(1,keepdims=True); S=C.swapaxes(1,2)@C/len(X); ev=np.linalg.eigvalsh(S)[:,::-1]; tr=ev.sum(1,keepdims=True)
    out["memory shape"]=np.c_[ev/tr,np.log(tr+1e-12),tr**2/(ev**2).sum(1,keepdims=True)]
    # what a fitted decoder could read from the final state, per input position and for the leaders
    Z=np.concatenate([H[:,-1],np.ones((n,len(X),1))],2); G=Z.swapaxes(1,2)@Z+1e-3*np.eye(17); 
    s=np.sort(X,1); one=np.eye(10)[Q[:,-2]]; top=np.eye(10)[Q[:,-1]]
    tgt=np.c_[X,s[:,-1],s[:,-2],s[:,-1]-X[:,-1],np.maximum.accumulate(X,1)[:,4],one,top]; tgt=tgt-tgt.mean(0)
    B=np.linalg.solve(G,Z.swapaxes(1,2)@tgt[None]); res=tgt[None]-Z@B
    out["what memory contains"]=1-(res**2).sum(1)/(tgt**2).sum(0)
    gO=np.linalg.norm(Oc,axis=1); k=np.argsort(-abs(a)*gO,1)[:,:5]; t=lambda v:np.take_along_axis(v,k,1)
    d=np.diagonal(R,axis1=1,axis2=2)
    out["five main units"]=np.concatenate([t(a),t(d),t(gO),t(np.linalg.norm(R,axis=2)),t(np.linalg.norm(R,axis=1)),t(R.sum(2)),t(R.sum(1))]+[np.take_along_axis(np.take_along_axis(R,k[:,:,None],1),k[:,None,:],2).reshape(n,-1)],1)
    out["matrix sizes"]=np.stack([np.linalg.norm(a,axis=1),np.linalg.norm(R,axis=(1,2)),np.linalg.norm(Oc,axis=(1,2)),a.sum(1),R.sum((1,2)),(a*np.abs(a)).sum(1),up.sum(1),np.einsum("ni,nij,nj->n",a,R,a)],1)
    return out
