"""Choose layouts by agreement of conditional calculations on six development neighborhoods."""
import sys
from hashlib import sha256
from time import process_time
import numpy as np
import area
from explore import dev,proxy
from balance import roles,exposure
from layout import options,build
from center import compute,TMP

def profiles(tab,prior=.75):
    t,n,_=tab.shape
    flat=tab.reshape(-1,22)
    a,b,size,M,Q,T=roles(flat)
    upper,lower=exposure(a,b,4.)
    terms=[]
    def add(group,f,n,mu,ss):
        h=np.zeros((len(f),n))
        np.add.at(h,(np.arange(len(f))[:,None],group),f)
        if n==100:
            h-=(np.arange(n)%11!=0)*(mu/90)
        else:
            h-=mu/n
        terms.append(h*ss)
    add(Q,size,10,1,.40)
    add(M,size,10,1,.25)
    add(10*M+Q,size,100,1,.15)
    add(10*Q+T,size,100,1,.07)
    add(10*M+Q,upper,100,.2,.4)
    add(10*Q+T,lower,100,.2,.50)
    xg=[]
    h=np.arange(len(flat))
    A,B,U=[flat[h,flat[:,j].astype(int)] for j in [10,11,12]]
    for x in (A,B,U,A-B,a,b,a/b,(flat[:,:10]>0).sum(-1)):
        xg.append(.15*np.eye(6)[np.digitize(x,np.quantile(x,np.arange(1,6)/6))])
    hist=np.column_stack(xg)
    hist-=np.average(hist,axis=0,weights=flat[:,-1])
    features=np.column_stack((*terms,hist)).astype('f')*prior
    return features.reshape(t,n,-1)

def calculate(block,ws,p,g,choices,**kwargs):
    t=options(block,choices=choices,scheme='boost',**kwargs)
    profiles0=profiles(t)
    y=[]
    for part in np.array_split(t.reshape(-1,22),max(1,choices//4)):
        z,d,_=compute(ws,part,detail=True)
        assert (z[...,2]==len(part)).all()
        y.append(d[...,:3].sum(-1).transpose(3,0,1,2))
    y=(np.concatenate(y).reshape(*t.shape[:2],*p.shape)-p)/np.sqrt((p*(1-p)).mean((0,2)))[:,None]
    y-=.8*y.mean(-1,keepdims=True)
    y=y.reshape(*t.shape[:2],-1)/np.sqrt(p.size)
    f=np.concatenate([profiles0,y.astype('f')],axis=2)
    f*=t[:,:,-1:]*t.shape[1]
    g[block]=f.transpose(1,0,2)
    return profiles0.shape[2]

def optimize(g,seed,passes=7):
    n,t,k=g.shape
    rng=np.random.default_rng(seed)
    norm=np.einsum('ijk,ijk->ij',g,g)
    s=rng.integers(0,t,n)
    h=np.arange(n)
    d=g[h,s].sum(0)
    for _ in range(passes):
        for i in rng.permutation(n):
            d-=g[i,s[i]]
            s[i]=np.argmin(norm[i]+g[i]@(2*d))
            d+=g[i,s[i]]
    # Score with the final exact sum, including the observed quadrature mass.
    out=g[h,s].sum(0,dtype=float)
    return s.astype('u1').reshape(-1,146),out

def choose(quick=False,output='indices'):
    count,blocks,choices,reps,levels=(4,4,8,2,[1,2]) if quick else (96,32,48,8,[1,2,4,8])
    w=dev(count,2420700)
    start=process_time()
    p=proxy(w,blocks)
    dim=profiles(options(0,choices=choices,scheme='boost')).shape[-1]+p.size
    g=np.empty((max(levels),146,choices,dim),np.float32)
    indices={}
    print('proxy',p.mean((0,2)),sha256(p.tobytes()).hexdigest(),flush=True)
    for block in range(max(levels)):
        r=calculate(block,w,p,g,choices)
        n=block+1
        if n not in levels:continue
        v=g[:n].reshape(-1,choices,dim)
        for key,matrix in [('primary',v),('geometry',np.ascontiguousarray(v[:,:,:r]))]:
            designs=[]
            for b in range(reps):
                ix,res=optimize(matrix,[2424800,n,b])
                t=build(ix,choices=choices,scheme='boost')
                den=t[:,-1].sum()/n
                score=np.linalg.norm(res)**2/(den**2)
                designs.append((score,b,ix))
            for score,b,ix in sorted(designs):
                t=build(ix,choices=choices,scheme='boost')
                y,_,_=compute(w,t)
                peak=y[...,1].max()/n
                if peak<=896000 or quick or key=='geometry':
                    break
            else:raise ValueError("all candidate rules too costly")
            indices[key+str(n)]=ix
            print(key,n,b,'objective',round(score/n,4),'max',peak,'lines',len(t),
                  'proxy ratios',np.round(np.mean((y[...,0]-p)**2,(0,2))*n*312.5/np.mean(p*(1-p),(0,2)),4),
                  sha256(ix.tobytes()).hexdigest(),'cpu',round(process_time()-start,2),flush=True)
    np.savez_compressed(TMP/(output+'.npz'),**indices)

if __name__=='__main__':choose('quick' in sys.argv,sys.argv[1] if len(sys.argv)>1 else 'indices')
