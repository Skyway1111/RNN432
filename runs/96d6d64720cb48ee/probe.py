import numpy as np
from predict import ptr,kernel,forecast,bands,tables,METHODS
from law import rng,model,contexts,iid,physical,ndtri,ndtr

def trace(w,ctx,tab,loc,sign,method):
    out=np.zeros(3); h=np.zeros((9,17,16))
    opt=METHODS[method] if isinstance(method,str) else method
    o=np.array(opt[:-1],np.int32)
    kernel().trace_one(ptr(w),ptr(ctx),ptr(tab),loc,sign,ptr(o),ptr(out),ptr(h))
    return out,h

def probe(b=0):
    w=model(b,1,5660000)[1]
    ctx=contexts([5660030+b,0],128)
    tb=tables(ctx,3)
    m=bands(ctx)
    a=forecast(w,ctx,'six')[0]
    c=forecast(w,ctx,'frozen')[0]
    i,r=np.unravel_index(np.einsum('nqi,ni->nq',c-a,m).argmax(),(len(ctx),6))
    print('example',ctx[i],a[i,r],c[i,r],m[i])
    loc=sorted(set(range(9))-set(ctx[i,3:].astype(int)))[r]
    print('cap',tb[i,:,1], 'loc',loc)
    sel = 1
    s = 0 if 0 in ctx[i,3:] or loc==0 or tb[i,sel,1]<0 else -1
    cap=tb[i,sel,1]
    x=ndtri(rng([5660090,b]).random((65536,9))*ndtr(cap))
    if s:x[:,0]=ndtri(ndtr(x[:,0])*.5/ndtr(cap))
    x[:,loc]=cap
    x[:,ctx[i,3:].astype(int)]=ctx[i,:3]
    hs=0
    wi=w[:16];R=w[16:272].reshape(16,16)
    H=[]
    for z in x.T:
        hs=np.maximum(np.asarray(hs)@R.T+z[:,None]*wi,0) if H else np.maximum(z[:,None]*wi,0)
        H.append(np.vstack((hs.mean(0),np.cov(hs.T))))
    H=np.array(H)
    for method in ['full','six','two','linear','frozen']:
        y,h=trace(w,ctx[i],tb[i,sel],loc,s,method)
        print(method,y/tb[i,sel,0])
        print('mean err, rms mean, std true/pred, max/neg eigen')
        print(np.round(np.column_stack([np.linalg.norm((h-H)[:,0],axis=1),np.linalg.norm(H[:,0],axis=1), np.sqrt(np.maximum(0,np.trace(H[:,1:],axis1=1,axis2=2))),np.sqrt(np.maximum(0,np.trace(h[:,1:],axis1=1,axis2=2))), np.linalg.eigvalsh(h[:,1:])[:,[0,-1]]]),5))
    print('Wi and row norms',np.c_[wi,np.linalg.norm(R,axis=1)])
if __name__=='__main__':probe()
