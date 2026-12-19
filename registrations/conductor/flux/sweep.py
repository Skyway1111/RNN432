"""Integrate velocity of each winning interface over all coordinate projections."""
from pathlib import Path
import sys,time
import numpy as np
from scipy.special import ndtr
from az import model, field

def curves(w,b,k):
    """Knots in u=x_k/(1+|x_k|); values of logits times (1-|u|)."""
    a,r,o=w
    n=len(b)
    h=np.zeros((n,len(a)))
    for x in b.T[:k]:
        h=np.maximum(h@r.T+x[:,None]*a,0.)
    t=np.tile([-1.,0.,1.],n)
    labels=np.repeat(np.arange(n),3)
    pre=np.zeros((len(t),len(a)))
    pre[::3]=-a
    pre[2::3]=a
    pre[1::3]=h@r.T
    for j in range(k,b.shape[1]):
        if j!=k:
            s=b[labels,j]*(1-abs(t))
            pre=h@r.T+s[:,None]*a
        index,c=np.where(((pre[:-1]<0)&(pre[1:]>0) | (pre[:-1]>0)&(pre[1:]<0)) & (labels[1:]==labels[:-1])[:,None])
        p=pre[index,c]
        u=p/(p-pre[index+1,c])
        order=np.lexsort((u,index))
        at=index[order]
        step=u[order]
        insert=at+1+np.arange(len(at))
        keep=np.ones(len(t)+len(insert),bool)
        keep[insert]=False
        prev=keep.cumsum()-1
        h=pre[prev]
        h[insert]+=step[:,None]*(pre[at+1]-pre[at])
        h[insert,c[order]]=0.
        np.maximum(h,0,out=h)
        orig=t
        t=t[prev]
        t[insert]+=step*(orig[at+1]-orig[at])
        labels=labels[prev]
    return labels,t,h@o.T

def switches(w,b,k):
    lab,t,z=curves(w,b,k)
    win=z.argmax(1)
    valid=(lab[1:]==lab[:-1])&(t[1:]>t[:-1])
    ix,=np.where(valid&(win[1:]!=win[:-1]))
    src,dst=win[ix],win[ix+1]
    row=lab[ix]
    lo,hi=t[ix],t[ix+1]
    left,right=z[ix],z[ix+1]
    result=[]
    for _ in range(z.shape[1]):
        if not len(src):break
        ids=np.arange(len(src))
        v=left[ids,src,None]-left
        g=right-right[ids,src,None]
        # At endpoints with tied maxima prefer the continuation inside the open interval.
        eligible=(g>0) & (v>=0)
        roots=np.divide(v,v+g,where=eligible,out=np.full_like(v,np.inf))
        target=roots.argmin(1)
        step=roots[ids,target]
        u=lo+step*(hi-lo)
        genuine=(step>1.e-13)&(step<1-1.e-13)
        result.append(np.stack([row[genuine],u[genuine],src[genuine],target[genuine]],axis=1))
        work=(target!=dst)&(step<1.)
        if not work.any():break
        lo,hi,row,src,dst=lo[work],hi[work],row[work],target[work],dst[work]
        left,right=left[work],right[work]
    else:raise AssertionError('cyclic envelope')
    out=np.concatenate(result) if result else np.zeros((0,4))
    I,U,p,q=out.T
    x=b[I.astype(int)].copy()
    x[:,k]=U/(1-abs(U))
    hit=valid&(np.linalg.norm(z[:-1],axis=1)==0)&(np.linalg.norm(z[1:],axis=1)==0)
    keep=np.exp(-x[:,k]**2/2)>0.
    return x[keep],p[keep].astype(int),q[keep].astype(int),[len(z),hit.sum()]

def boundary(w,x,p,q,k,weights):
    h=field.states(w,x)[0]
    kx=np.arange(len(x))
    y=x.argsort(1)[:,-2]
    adj=np.eye(len(weights))[q]-np.eye(len(weights))[p]
    bp=field.backward(w,h,adj)
    grad=bp @ w.Wi
    velocity=grad[:,k]
    rate=np.exp(-x[:,k]**2/2)/np.sqrt(2*np.pi)/(abs(grad)@weights)
    m=h[-1]@w.Wo.T
    err=(m.max(1)-np.minimum(m[kx,p],m[kx,q]))
    stretch=np.linalg.norm(grad,axis=1)
    assert np.min(velocity,initial=1.)>0
    assert np.max(err,initial=0.)<1.e-5, np.max(err)
    ga=bp.transpose(0,2,1)@x[:,:,None]
    gr=bp.transpose(0,2,1)@h[:-1].transpose(1,0,2)
    go=adj[:,:,None]*h[-1,:,None,:]
    J=np.concatenate([ga[:,:,0],gr.reshape(len(x),len(w.Wi)**2),go.reshape(len(x),len(w.Wo)*len(w.Wi))],axis=1)
    return rate,J,grad,y,velocity,stretch

def audit(w,x,p,q,k,J,grad):
    import torch
    u=torch.tensor(field.pack(w),requires_grad=True)
    v=torch.tensor(x,requires_grad=True)
    a,r,o=field.unpack(u,16,10)
    state=v.new_zeros((len(x),16))
    for val in v.T:
        state=(state@r.T+val[:,None]*a).relu()
    logits=state@o.T
    i=np.arange(len(x))
    prob=(logits[i,q]-logits[i,p])
    np.testing.assert_allclose(prob.detach().numpy(),0.,atol=1.e-7)
    torchW,torchX=torch.autograd.grad(prob.sum(),(u,v))
    np.testing.assert_allclose(torchX.numpy(),grad,atol=1.e-8,rtol=1.e-8)
    np.testing.assert_allclose(torchW.numpy(),J.sum(0),atol=1.e-7,rtol=1.e-8)
    b=x.copy()
    eps=np.maximum(1,abs(x[:,k]))*1.e-9
    b[:,k]-=eps
    yl=(field.states(w,b)[0][-1]@w.Wo.T).argmax(1)
    b[:,k]+=2*eps
    yr=(field.states(w,b)[0][-1]@w.Wo.T).argmax(1)
    assert ((yl==p)&(yr==q)).all()

def draw(w,n,seed,check=False):
    rng=np.random.default_rng(seed)
    ws=np.ones(10)/10
    total=np.zeros(2)
    begin=time.process_time()
    rows=[]
    for k in range(10):
        b=rng.normal(size=(n,10))
        x,p,q,nk=switches(w,b,k)
        rate,J,M,y,v,s=boundary(w,x,p,q,k,ws)
        if check:audit(w,x,p,q,k,J,M)
        f=rate/(10*n)
        rows.append(dict(x=x,p=p,q=q,y=y,J=J,f=f,g=M,k=np.full_like(p,k)))
        total+=nk
    out={key:np.concatenate([row[key] for row in rows]) for key in rows[0]}
    out['dead']=total[1]
    print('n',n,'sec',round(time.process_time()-begin,3),'knots and dead intervals',total,'crossings',len(out['y']),flush=True)
    return out

def summary(w,d):
    x,p,q,y,J,f,g=[d[k] for k in ('x','p','q','y','J','f','g')]
    sign=(y==q)*1.-(p==y)
    G=(f*sign)@J
    activity=f@np.abs(J)
    print('dacc norm',np.linalg.norm(G),'transition sensitivity',np.linalg.norm(activity),'correct',np.linalg.norm((f*abs(sign))@np.abs(J)))
    print('max',np.argsort(-abs(G))[:6],np.sort(abs(G))[-6:],'abs',np.argsort(-activity)[:6],np.sort(activity)[-6:])
    # Gaussian-preserving infinitesimal rotation of x_1 and x_2 should conserve every choice marginal.
    response=(x[:,0]*g[:,1]-x[:,1]*g[:,0])
    marginal=np.bincount(q,weights=response*f,minlength=10)-np.bincount(p,weights=response*f,minlength=10)
    assert np.max(abs((J*field.pack(w)[None,:]*np.r_[np.ones(16),np.zeros(416)]).sum(1)),initial=0)<1e-5
    print('rotation marginal',np.round(marginal,5),'abs rate',abs(response)@f,'wrong↔wrong mass',np.mean(sign==0))
if __name__=='__main__':
    n=int(sys.argv[1])
    for name in model.NAMES:
        print(name)
        w=model.load(name)
        data=draw(w,n,883000,check=n<=128)
        summary(w,data)
