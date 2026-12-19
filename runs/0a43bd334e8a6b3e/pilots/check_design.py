"""Selection pilots. Only development neurons. Compare an excluded base and unseen noise."""
import sys
import numpy as np
from explore import TMP,dev,proxy
from layout import options
from thin import moments,pick
from center import solve

def get_proxy(count):
    p=TMP/f'full-{count}.npy'
    if not p.exists():
        np.save(p,proxy(dev(count,2420700),24))
    return np.load(p)

def measure(tab,w):
    scores=[]
    for x in np.array_split(tab.reshape(-1,22),max(1,len(tab)//4)):
        z,d,_=solve(w,x,detail=True,name='dense')
        assert (z[...,2]==len(x)).all()
        scores.append(d[...,:3].sum(-1).transpose(3,0,1,2).astype('f'))
    return np.concatenate(scores).reshape(*tab.shape[:2],*w.shape[:3])

def base(block,scheme='late',choices=48,weight_count=96,mode='normal',**kw):
    table=options(block,choices=choices,scheme=scheme,**kw)
    filename=TMP/f"sel.{scheme}.{choices}.{block}.{mode}.{weight_count}.{list(kw.values())}.npz"
    if not filename.is_file():
        training=measure(table,dev(weight_count,2420700))
        held=measure(table,dev(16))
        np.savez(filename,training=training,held=held)
    truth=get_proxy(weight_count)
    other=np.load(TMP/'consensus-16.npy')
    with np.load(filename) as z:
        target=(z['training']-truth)/np.sqrt(np.mean(truth*(1-truth),axis=(0,2)))[:,None]
        held=(z['held']-other)/np.sqrt(np.mean(other*(1-other),axis=(0,2)))[:,None]
    return table,target.astype('f'),held.astype('f'),moments(table).astype('f')

def featuremat(rows,ignore,amp=.5,damp=.4,noise=1.,recenter=False):
    tab,y,h,f=rows
    if ignore>=0:y=y[:,:,np.arange(6)!=ignore]
    v=y+(damp-1)*y.mean(-1,keepdims=True)
    if recenter:
        g=(y**2).mean(-1,keepdims=True)
        v=v+recenter*((g-g.mean((0,1),keepdims=True)))
    if noise!=1:v[:,:,:,1,:]*=noise
    v=v.reshape(*v.shape[:2],-1)
    v/=np.sqrt(v.shape[-1])
    s=np.concatenate((v,amp*f),axis=2).astype('f')
    return (s*(tab[:,:,-1:]*len(tab[0]))).transpose(1,0,2).copy().astype('f')

def inspect(data,n=1,reps=3,trials=None):
    t,n0=data[0].shape[:2]
    H=data[2]
    idx=np.arange(n0)
    print('rows',H.shape,flush=True)
    for a in trials or [(.5,.4),(.5,.2),(.3,.2),(.1,.2),(1.,.2),(.5,.2,.75),(.8,.4)]:
        scores=[]
        work=[]
        for i in range(6):
            mat=featuremat(data,i,*a)
            for b in range(reps):
                q=pick(mat,2424500+b,passes=7)
                ww=data[0][q,idx,-1]
                y=np.einsum('r,rabc->abc',ww/ww.sum(),H[q,idx])
                scores.append(y[i])
                work.append(y[np.arange(6)!=i])
        values=np.stack(scores)
        seen=np.concatenate(work)
        def loss(x):return np.mean(x**2,axis=(0,2))*312.5*n
        print(a,'held',loss(values).round(3),'center',loss(values-values.mean(-1,keepdims=True)).round(3),'seen',loss(seen).round(3),
              'base',np.round((values**2).reshape(6,-1).mean(1)*312.5*n,3),flush=True)

def group(n,scheme,choices=48,weight_count=96,**kw):
    return tuple(np.concatenate(x,axis=1) for x in zip(*(base(j,scheme,choices,weight_count,**kw) for j in range(n))))

if __name__=='__main__':
    scheme=sys.argv[1]
    n=int(sys.argv[2])
    quick='quick' in sys.argv
    data=group(n,scheme,8 if quick else 48,8 if quick else 96)
    inspect(data,n,1 if quick else 4,[(.5,.2)] if quick else None)
