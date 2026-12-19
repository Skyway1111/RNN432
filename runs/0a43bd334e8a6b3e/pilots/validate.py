"""Cross-fitted layout checks against an independent conditional consensus."""
from thin import *
def devbank(t,seed,method,directions,block=0):
    path=TMP/f'probe-{t}-{seed}-{method}-{block}.npz'
    w=dev(16)
    if not path.exists():
        tabs=bank(t,seed,method,block)
        y=[]
        for x in np.array_split(tabs.reshape(-1,22),max(1,t//4)):
            z,d,_=solve(w,x,detail=True,name="dense")
            assert (z[...,2]==len(x)).all()
            y.append(d[...,:3].sum(-1).transpose(3,0,1,2))
        np.savez(path,raw=np.concatenate(y).reshape(t,-1,*w.shape[:3]))
    return np.load(path)['raw']

def train(t,seed,method,directions,block=0):
    tab,w,C,p,a=subset(t,seed,method,directions,block)
    target=TMP/f"full-{directions}.npy"
    if not target.is_file():
        from explore import proxy
        q=proxy(dev(directions,2420700),4 if directions==8 else 32)
        np.save(target,q)
    q=np.load(target)
    print('placement bias',np.mean((p-q)**2,axis=(0,2))*312/np.mean(q*(1-q),axis=(0,2)),flush=True)
    a=(a*np.sqrt(p*(1-p))+p-q)/np.sqrt(q*(1-q))
    f=moments(tab)
    held=devbank(t,seed,method,directions,block)
    c=np.load(TMP/'consensus-16.npy')
    dy=(held-c)/np.sqrt(np.mean(c*(1-c),axis=(0,2)))[:,None]
    return tab,w,C,p,a,f,dy

def baseviews(a):
    return a.mean(-1,keepdims=True),a-a.mean(-1,keepdims=True)

def evaluate(dataset,ignore,feature,damp,hold=None,reps=5,local=0.,slope=0.,n=1,reg=0.):
    tab,w,C,p,a,f,dy=dataset
    t,h=w.shape
    idx=np.arange(h)
    k=np.arange(6)!=ignore
    y=a[:,:,k]
    h0,h1=baseviews(y)
    z=h1+damp*h0
    z=z.reshape(t,h,-1)
    z=z/np.sqrt(z.shape[-1])
    mat=np.concatenate((z,f*feature),axis=-1)
    v=(mat*w[:,:,None]*h).transpose(1,0,2)
    costs=[]
    scores=[]
    for b in range(reps):
        s=pick(v,2423900+b,passes=6)
        ww=w[s,idx]
        if reg>0:
            mm=mat[s,idx]
            G=mm@mm.T
            G[np.diag_indices(len(G))]+=reg
            ww=np.clip(ww-np.linalg.solve(G,mm@(ww@mm)),.333*ww,1.667*ww)
        norm=ww.sum()
        yh=np.einsum('r,rabc->abc',ww/norm,dy[s,idx])
        ys=np.einsum('r,rabc->abc',ww/norm,a[s,idx])
        scores.append([yh,ys])
        costs.append(C[s,idx].sum()+h*720+2048)
    return np.stack([q[0] for q in scores]),np.stack([q[1] for q in scores]),costs

def loop(dataset,values,reps=6):
    for f,d,r in values:
        arr=[evaluate(dataset,j,f,d,reps=reps,reg=r) for j in range(6)]
        held=np.concatenate([row[0][:,j:j+1] for j,row in enumerate(arr)],axis=1)
        seen=np.concatenate([row[0][:,np.arange(6)!=j] for j,row in enumerate(arr)],axis=1)
        fit=np.concatenate([row[1][:,np.arange(6)!=j] for j,row in enumerate(arr)],axis=1)
        def risk(x):return np.mean(x*x,axis=(0,1,3))*312
        print(f,d,r,'held',risk(held).round(3),'center',risk(held-held.mean(-1,keepdims=True)).round(3),
          'seen',risk(seen).round(3),'fit',risk(fit).round(3),'by',np.round(np.mean(held*held,(0,2,3))*312,3),flush=True)

if __name__=='__main__':
    method=int(sys.argv[1])
    quick='quick' in sys.argv
    values=[(.5,.4,0),(.5,1.,0),(.5,.4,.5),(1.,.4,0),(1.,.4,1.),(1.,1.,0),(1.,1.,1.),
            (.25,.4,0),(0.,.4,0),(.5,.15,0),(1.,.15,0),(2.,.25,0),(.5,.7,.25)]
    ds=train(12 if quick else 80,2423000,method,8 if quick else 96)
    loop(ds,values[:2] if quick else [values[j] for j in (0,1,3,7,8,9)],reps=2 if quick else 4)
