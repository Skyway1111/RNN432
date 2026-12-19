"""Optional tuning of analogue band weights on six development neighborhoods."""
import numpy as np
import sys
from check_design import *
from balance import roles,exposure

def evaluate_boxes(tab,w):
    scores=[]
    for x in np.array_split(tab.reshape(-1,22),max(1,len(tab)//4)):
        z,d,_=solve(w,x,detail=True,name='dense')
        assert (z[...,2]==len(x)).all()
        scores.append(d[...,:3].transpose(3,4,0,1,2).astype('f'))
    return np.concatenate(scores).reshape(*tab.shape[:2],3,*w.shape[:3])

def recover(block,scheme,choices=48,num=96):
    table=options(block,choices=choices,scheme=scheme)
    filename=TMP/f'bands-{scheme}-{choices}-{num}-{block}.npz'
    if not filename.exists():
        y=evaluate_boxes(table,dev(num,2420700))
        g=evaluate_boxes(table,dev(16))
        np.savez(filename,y=y,g=g)
    with np.load(filename) as z:return z['y'],z['g']

def scoremat(tab,bands,target):
    a,b,s,M,Q,T=roles(tab)
    upper,lower=exposure(a,b,5.)
    z=(bands-s[:,:,None,None,None]*target)
    z/=np.sqrt(np.mean(target*(1-target),axis=(0,2)))[:,None]
    return z,s,upper,lower

def adjust(tab,y,p,held,probe,drop,damp,reg,prior=.10):
    y,s,upper,lower=scoremat(tab,y,p)
    estimate=scoremat(tab,held,probe)[0]
    mask=np.arange(6)!=drop
    v=y[:,:,mask]
    v+=(damp-1)*v.mean(-1,keepdims=True)
    v=v.reshape(s.size,-1)
    v/=np.sqrt(v.shape[-1])
    z=np.sqrt((v*v).sum(1)+prior**2)
    x=tab[:,18:21].ravel().copy()
    cov=v@v.T
    c0=cov@x
    rms=np.sqrt((s.ravel()*.5)**2+.1*(np.ravel(upper)+np.ravel(lower))**2+.005)
    res=[]
    for r in reg:
        if r==0:
            w=x
        else:
            W=cov.copy()
            W[np.diag_indices(len(x))]+=r*z*z
            d=np.linalg.solve(W,c0)
            w=np.clip(x-d,.25*x,1.75*x)
        w/=w@s.ravel()
        q=np.einsum('ra,rabcd->bcd',w.reshape(s.shape),estimate)
        res.append(q)
    return np.stack(res)
if __name__=='__main__':
    scheme=sys.argv[1]
    n=int(sys.argv[2])
    quick='quick' in sys.argv
    choices,num=(8,8) if quick else (48,96)
    data=group(n,scheme,choices,num)
    h,g=[np.concatenate(v,axis=1) for v in zip(*(recover(j,scheme,choices,num) for j in range(n)))]
    target=get_proxy(num)
    probe=np.load(TMP/'consensus-16.npy')
    reg=[0,4.,2.,1.,.4,.2,.1]
    for trial in ([(.5,.35)] if quick else [(.5,.35),(.8,.2),(.1,.2)]):
        scores=[]
        for i in range(6):
            mat=featuremat(data,i,*trial)
            for b in range(1 if quick else 8):
                mask=pick(mat,2424500+b,passes=7)
                pair=(mask,np.arange(len(mask)))
                out=adjust(data[0][pair],h[pair],target,g[pair],probe,i,.35,reg)
                scores.append(out[:,i])
        z=np.stack(scores)
        def mse(a):return np.mean(a*a,axis=(0,3))*n*312.5
        print(scheme,n,trial)
        print(np.column_stack([reg,mse(z),mse(z-z.mean(-1,keepdims=True))]).round(3),flush=True)
