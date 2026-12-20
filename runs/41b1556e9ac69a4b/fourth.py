"""Exploratory negative fourth-value quadrature, same 24 copies as the split4 diagnostic."""
from shared import *

N=240*4*4

def nodes():
    c,m=splitgrid(4)
    low,mass=restricted(2,0.,.5)
    # Same gap fractions and positions as the first plane of split4.
    sf=ndtr(-c[:N,3:5])/ndtr(-c[:N,5,None])
    extra=[]
    for f in low:
        v=c[:N].copy()
        v[:,3:5]=-ndtri(sf*(1-f))
        v[:,5]=ndtri(f)
        extra.append(v)
    centers=np.concatenate([c,*extra])
    weight=np.concatenate([m,*[w*m[:N]/m[:N].sum() for w in mass]])
    assert np.all(weight>0) and (c[:N,5]<0).all() and (c[N:,5]>0).all()
    for j in range(4):
        x=ndtr(-centers[:,5])
        exact=np.prod(np.arange(4,4+j)/np.arange(11,11+j))
        np.testing.assert_allclose(np.dot(weight[N:],x[N:]**j),exact,atol=2e-13)
    return centers,weight

def test():
    c,m=nodes()
    w=read_model(0)+.002*rng(5450750).normal(size=432)
    print('quadrature smoke old total mass, new total and negative probability',m[:4*N].sum(),m[N:].sum(),m[4*N:].sum())
    check(w,c[4*N::N])
    print('new negative validation smoke',grid_reference(w,c[4*N:4*N+64],m[4*N:4*N+64],[5450751]))

def predict():
    c,m=nodes()
    h=hashlib.sha256()
    start=time.perf_counter()
    forecasts=[]
    for i,(b,j,s,w) in enumerate(copies()):
        p,work=all_at_once(w,c[::240])
        hit=cond(p.reshape(-1,7,3),c)*m
        val=hit.reshape(6,N).sum(1)
        cost=work[:,:3].sum(1).reshape(6,16).sum(1)
        old=np.load(loc('integrated',i))['table'][1]
        err=abs(val[:4].sum()-old[0])
        assert err<1e-9
        a=np.r_[val,cost,err]
        h.update(a.tobytes())
        forecasts.append(a)
        np.save(loc('fourth',i).with_suffix('.npy'),a)
        print('shared grid',i+1,NETS[b],j,s,'old-new max abs check',err,'work ratio',cost[:4].sum()/old[1],
              'elapsed',round(time.perf_counter()-start,2),'SHA256',h.hexdigest())
    np.save(TMP/'fourth.npy',forecasts)

def validate():
    c,m=nodes()
    start=time.perf_counter()
    truth=[]
    for i,(b,j,s,w) in enumerate(copies()):
        halves=[]
        for t in range(2):
            old=grid_reference(w,c[:N],m[:N],[5457100+b,j,s,t])
            new=grid_reference(w,c[4*N:],m[4*N:],[5458200+b,j,s,t])
            halves.append([old,new])
        truth.append(halves)
        print('negative grid',i+1,'elapsed',round(time.perf_counter()-start,2),fmt(halves))
    np.save(TMP/'negative.npy',truth)
    report()

def report(path=TMP):
    z=np.load(path/'fourth.npy').reshape(6,REP,2,-1)
    data=np.load(path/'integrated.npz')['values']
    h=np.load(path/'negative.npy').reshape(6,REP,2,2,2)
    g=data[...,6:8]
    raw=data[...,8:10]/(FULL//2)
    v=raw.mean(-1)-raw.prod(-1)
    a=z[...,:4].sum(-1)
    b=z[...,1:6].sum(-1)
    assert abs(a-data[...,1]).max()<1e-9
    old,delta=g-raw,h[...,1]-h[...,0]
    print('Post hoc one negative U node vs two. Same 3 positive nodes, 4x4 gap grid, 240 placements. Physical halves use original positive rows plus new PCG64 [5458200+b,j,s,t] negative rows.')
    print('Replayed all ordinary split4 integrated pair forecasts with shared tree, maximum discrepancy',z[...,-1].max())
    print('mean total bias, projected-grid bias, grid bias, total MSE, projection MSE, pure grid MSE, 2cross, shared work incl setup, total MSE/iid at that work')
    pure=[]
    for tag,u,outer,work in [('old',a,old,z[...,6:10].sum(-1)),('extra',b,old+delta,z[...,7:12].sum(-1))]:
        full=u[...,None]-raw
        rem=full-outer
        pure.append(outer.prod(-1))
        score=np.stack([full.mean(-1),rem.mean(-1),outer.mean(-1),full.prod(-1),rem.prod(-1),outer.prod(-1),
                        full.prod(-1)-rem.prod(-1)-outer.prod(-1),work+32768,v/np.floor((work+32768)/2880)],-1)
        avg=score.mean((0,1))
        for s,sigma in enumerate(SCALES):
            print(sigma,tag,fmt(avg[s,:-1]),avg[s,3]/avg[s,-1])
    boots=rng(5458300).integers(REP,size=(20000,6,REP))
    ratios=[x[np.arange(6)[None,:,None],boots].mean((1,2)) for x in pure]
    for s,sig in enumerate(SCALES):
        print(sig,'pure ratio and descriptive direction interval',fmt([pure[1][:,:,s].mean()/pure[0][:,:,s].mean(),*np.quantile(ratios[1][:,s]/ratios[0][:,s],[.025,.975])]))
        print('predicted vs physical change by copy',fmt(np.stack([b-a,delta.mean(-1)],-1)[:,:,s]))

if __name__=='__main__': globals()[sys.argv[1]]()
