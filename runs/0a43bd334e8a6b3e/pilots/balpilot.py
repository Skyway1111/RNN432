from explore import *
from balance import adjust,roles
from center import solve

def setup(n=1,r=64,cache=True):
    key=TMP/f'pilot-{n}-{r}.npz'
    w=dev()
    if cache and key.exists():
        a=np.load(key)
        return a['t'],a['wt'],a['d']
    rows=[]
    for j in range(r):
        tab,wt=area.block(range(n),2422000+j,raw=True,near=0)
        y,d,t=solve(w,tab,detail=True,name='dense')
        assert (y[...,2]==len(tab)).all()
        rows.append((tab,wt,d[...,:3]))
    t,wt,d=[np.stack(x) for x in zip(*rows)]
    if cache:np.savez(key,t=t,wt=wt,d=d)
    return t,wt,d

def ratios(e,p,n):
    g=e*e * (900000*n//2880)
    values=g.mean((1,3))/np.mean(p*(1-p),axis=(0,2))
    centered=(e-e.mean(-1,keepdims=True))**2*(900000*n//2880)
    cent=centered.mean((1,3))/np.mean(p*(1-p),axis=(0,2))
    print('avg, cent, q10, q90',np.r_[values.mean(0),cent.mean(0),np.quantile(values,[.1,.9],axis=0).ravel()].round(3),flush=True)

def report(n=1,r=64):
    t,w,d=setup(n,r)
    p=np.load(TMP/'consensus-16.npy')
    size=np.stack([roles(x)[2] for x in t])
    err=size[:,None,None,None,:,:]-d
    def show(weights):
        delta=(1-p)-np.einsum('rabcik,rik->rabc',err,weights)
        ratios(delta,p,n)
    print('untouched')
    show(t[:,:,18:21])
    print('plain')
    show(np.broadcast_to(w[:,:,None],size.shape))
    for coef in [(1,0,1,0,0,0),(1,1,1,1,0,0),(1,1,1,1,1,1),(1,1,1,1,2,4),
                 (2,1,1,.1,2,1),(2,1,1,.25,1,.5,.5,.25,.25,1,1),(1,1,.5,.5,1,1,1,.5,.5,1,1)]:
        for reg in (1.,3.,6.):
            weights=np.stack([adjust(x,q,terms=coef,reg=reg,prior=.02) for x,q in zip(t,w)])
            print(coef,reg,'w-rms',round(np.sqrt(((weights/(w[:,:,None])-1)**2).mean()),3))
            show(weights)

if __name__=='__main__': report(*map(int,sys.argv[1:]))
