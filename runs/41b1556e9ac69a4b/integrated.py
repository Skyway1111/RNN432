"""Positive all-placement quadrature. Separate integration error from propagation error."""
from score import *
from scipy.special import roots_jacobi, roots_legendre
from scipy.linalg import eigh_tridiagonal
from itertools import permutations
from az.panel import choices

PLACES=np.array([(i,j,k) for i,j,k in permutations(range(10),3) if k>max(i,j)])
FULL=2**23
REP=2
LEVEL=4
CELL=16
@lru_cache
def rule(n,a,b):
    z,v=roots_jacobi(n,b-1,a-1)
    return (z+1)*.5,v/v.sum()

def restricted(n,l,h):
    # Gaussian rule for Beta(7,4) restricted to [l,h]. The auxiliary rule integrates
    # all polynomials needed by the n-step recurrence exactly in real arithmetic.
    u,p=roots_legendre(16)
    x=l+(u+1)*(h-l)/2
    w=840*(h-l)/2*p*x**6*(1-x)**3
    alpha=[]
    beta=[]
    v=np.sqrt(w/w.sum())
    prev=np.zeros_like(v)
    for j in range(n):
        alpha.append(v@(x*v))
        z=(x-alpha[-1])*v-prev
        r=np.linalg.norm(z)
        prev=r*v
        v=z/r
        beta.append(r)
    f,Q=eigh_tridiagonal(alpha,beta[:-1])
    return f,w.sum()*Q[0]**2


@lru_cache
def splitgrid(n):
    # Allocate extra resolution near U=0, B=U and A=B without reading network responses.
    a,b=n-3,3
    f,v=[np.concatenate(values) for values in zip(restricted(a,0,.5),restricted(b,.5,1))]
    yr,wr=rule(n,2,2)
    yt,wt=rule(n,2,1)
    rr=1-yr**2
    tt=1-yt**2
    w=wr*2*(1+yr)/3
    wh=(v[:,None,None]*w[None,:,None]*wt[None,None,:]).ravel()
    F,R,T=[x.ravel() for x in np.meshgrid(f,rr,tt,indexing='ij')]
    top=np.stack([-ndtri((1-F)*R*T),-ndtri((1-F)*R),ndtri(F)],1)
    c=np.column_stack([np.tile(PLACES,(len(top),1)),np.repeat(top,len(PLACES),axis=0)])
    assert (wh>0).all() and len(c)==240*n**3
    for p in range(2*a):
        expected=np.prod(np.arange(7,7+p)/np.arange(11,11+p))
        np.testing.assert_allclose(wh@(F**p),expected,atol=1e-13)
    np.testing.assert_allclose([wh@(F<.5), wh@R, wh@T, wh@(R*T)], [176/1024,2/3,.5,1/3],atol=2e-13)
    return c,np.repeat(wh/len(PLACES),len(PLACES))



def copies():
    for b in range(6):
        for j in range(REP):
            noise=rng(5457000+b,j).standard_normal(432)
            for s,sigma in enumerate(SCALES):
                yield b,j,s,read_model(b)+sigma*noise

def compute(w,c,m):
    table=[]
    for name in ['s4','pair']:
        start=time.perf_counter()
        p,cost=reuse(w,c) if name=='s4' else estimate(w,c,*PRIMARY)
        table.append([m@cond(p,c),32768+cost[:,:3].sum(),time.perf_counter()-start])
    return np.array(table)

def grid_reference(w,c,m,key):
    # Each validation draw is paired to a known quadrature point, never a forecast feature.
    gen=rng(*key)
    total=0.
    for k in range(0,len(c),64):
        block=c[k:k+64]
        y,_=sample(w,block,CELL,gen,gates=False)
        total+=m[k:k+64]@cond(y,block)
    return total

def raw(w,n,key):
    g=rng(*key)
    hits=0
    for _ in range(n//32768):
        y,z=choices(w,g.standard_normal((32768,10)))
        hits+=(y==z).sum()
    return hits

def preflight():
    c,m=splitgrid(LEVEL)
    assert len(c)==240*LEVEL**3 and np.all(m>0.)
    np.testing.assert_allclose(m.sum(),1,atol=2e-14)
    w=read_model(0)+.002*rng(5450600).normal(size=432)
    z=compute(w,c[::61].copy(),m[::61]*61)
    print('split4',len(c),m.min(),m.sum(),'interleaved smoke',z,'projected seconds',z[:,2].sum()*61*6*REP*2)
    print('pilot grid truth',grid_reference(w,c[:64],m[:64]/m[:64].sum(),[5450601]),'raw',raw(w,32768,[5450602]))
    seq=rng(5450603).standard_normal((4096,10))
    y,t=choices(w,seq)
    h=np.zeros((len(seq),16))
    for x in seq.T: h=np.maximum(0.,h@w[16:272].reshape(16,16).T+x[:,None]*w[:16])
    np.testing.assert_equal((h@w[272:].reshape(10,16).T).argmax(1),y)
    np.testing.assert_equal(np.argsort(-seq,axis=1)[:,1],t)
    print("Independent NumPy raw recurrence and label check",len(y))

def predict():
    c,m=splitgrid(LEVEL)
    start=time.perf_counter()
    h=hashlib.sha256()
    for i,(b,j,s,w) in enumerate(copies()):
        table=compute(w,c,m)
        np.savez(loc('integrated',i),w=w,table=table)
        h.update(w.tobytes())
        h.update(table[:,:2].tobytes())
        print('integrated',i+1,NETS[b],j,s,'elapsed',round(time.perf_counter()-start,2),'running SHA256',h.hexdigest())

def measure():
    c,m=splitgrid(LEVEL)
    data=[]
    start=time.perf_counter()
    for i,(b,j,s,w) in enumerate(copies()):
        with np.load(loc('integrated',i)) as z:
            np.testing.assert_array_equal(w,z['w'])
            table=z['table']
        grid=np.array([grid_reference(w,c,m,[5457100+b,j,s,t]) for t in range(2)])
        full=np.array([raw(w,FULL//2,[5457200+b,j,s,t]) for t in range(2)])
        data.append(np.r_[table.T.ravel(),grid,full])
        print('whole',NETS[b],j,SCALES[s],'s4/pair, MAC, wall s, physical grid halves, raw independent hit halves',fmt(data[-1]),'elapsed',round(time.perf_counter()-start,2))
    a=np.stack(data).reshape(6,REP,2,-1)
    np.savez(TMP/'integrated.npz',values=a)
    report(a)

def report(a):
    p=a[...,:2]
    mac=a[...,2:4]
    grid=a[...,6:8]
    raw=a[...,8:10]/(FULL//2)
    y=raw[...,None,:]
    g=grid[...,None,:]
    v=raw.mean(-1)-raw.prod(-1)
    within=(p[...,None]-g).prod(-1)
    outer=(grid-raw).prod(-1)
    total=(p[...,None]-y).prod(-1)
    cross=total-within-outer[...,None]
    iid=v[...,None]/np.floor(mac/2880)
    stats=np.stack([p-raw.mean(-1,keepdims=True),p-grid.mean(-1,keepdims=True),total,within,
                    np.broadcast_to(outer[...,None],p.shape),cross,iid,mac,a[...,4:6]],-1)
    print('Descriptive split4 stress test. 24 development copies, only two directions/base. PCG64 5457000+b,j weights, 5457100+b,j,s,t physical grid, 5457200+b,j,s,t raw truth.')
    print('All 240 placements x 4^3 nodes. Half denominators grid 16 per cell, raw',FULL//2,'per copy per half. Cross products of independent halves correct all squares.')
    bs=rng(5457300).integers(REP,size=(20000,6,REP))
    sample=stats[np.arange(6)[None,:,None],bs].mean((1,2))
    for s,sigma in enumerate(SCALES):
        print(sigma,'bias vs raw, bias vs physical grid, MSE(total), MSE(projection), MSE(outer), 2cross, iid, MAC, wall seconds. total/iid and within-base 95% percentile.')
        row=stats[:,:,s].mean((0,1))
        for k,method in enumerate(('s4','pair')):
            ratio=sample[:,s,k,2]/sample[:,s,k,6]
            print(method,fmt(row[k]),fmt([row[k,2]/row[k,6],*np.quantile(ratio,[.025,.975])]))
        for j,tag in [(2,'total'),(3,'projection')]:
            print(tag,'pair/s4',row[1,j]/row[0,j],fmt(np.quantile(sample[:,s,1,j]/sample[:,s,0,j],[.025,.975])))
        d=p[:,:,s,1]-p[:,:,s,0]
        print('wrong sign vs full, grid',int(np.sum(d*(raw[:,:,s].mean(-1)-p[:,:,s,0])<0)),int(np.sum(d*(grid[:,:,s].mean(-1)-p[:,:,s,0])<0)),'of',d.size)
        for b,name in enumerate(NETS):
            print(sigma,name,'mean total error s4/pair, grid residual s4/pair',fmt(stats[b,:,s,:,:2].mean(0).T))

if __name__=='__main__': globals()[sys.argv[1]]()
