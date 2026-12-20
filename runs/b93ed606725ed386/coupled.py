"""Independent factorial check. Couple discrete vs continuous quantiles on all three axes."""
from experiment import *
from scipy.special import betaincinv
from nodes import extension, fourth

REPEATS=384
AXES=('exact','F','R','FR','T','FT','RT','FRT')

def discrete(x,w,u):
    v=np.cumsum(w)
    v[-1]=1.
    return x[np.searchsorted(v,u)]

def batch(w,g,n,check=False):
    # Shared lower and X quantiles across all 8 rules (bit=1 uses the original coarse axis).
    h=g.random((10,1680,n))
    f,p=fourth(2,3)
    r,a,_=extension(2)
    t,b,_=extension(1)
    F=[betaincinv(7,4,h[0]),discrete(f,p,h[0])]
    R=[np.sqrt(h[1]),discrete(1-r[::-1]**2,a[::-1],h[1])]
    T=[h[2],discrete(1-t[::-1]**2,b[::-1],h[2])]
    negative=F[0]<.5
    np.testing.assert_array_equal(negative,F[1]<.5)
    out=np.zeros((8,2))
    x=np.empty((10,1680,n))
    for j,f in enumerate(F):
        x[SLOTS[3],np.arange(1680)]=ndtri(f)
        x[SLOTS[4:],np.arange(1680)]=ndtri(f*h[4:])
        for k,r in enumerate(R):
            x[SLOTS[1],np.arange(1680)]=-ndtri((1-f)*r)
            for l,t in enumerate(T):
                x[SLOTS[0],np.arange(1680)]=-ndtri((1-f)*r*t)
                err=np.zeros_like(f)
                edges=(np.ones_like(f),r,r*t,np.zeros_like(f))
                for m in range(3):
                    size=edges[m]-edges[m+1]
                    x[SLOTS[2],np.arange(1680)]=-ndtri((1-f)*(edges[m+1]+h[3]*size))
                    p,y=classify(w,x.reshape(10,-1))
                    if check:
                        validate(w,x.reshape(10,-1),p,y)
                        assert np.all(y.reshape(240,7,n)==LABELS[:,None,m,None])
                    err+=size*(p!=y).reshape(f.shape)
                out[j+2*k+4*l]=[-(err*negative).mean(),-(err*(~negative)).mean()]
    return out

def draw(w,g,repeats):
    assert repeats%32==0
    return np.mean([batch(w,g,32) for _ in range(repeats//32)],0)

def pilot():
    w=read_model(0)+.004*rng(5540025).normal(size=432)
    print('paired factorial pilot',batch(w,rng(5540026),2,True))
    t=time.process_time()
    print(draw(w,rng(5540027),64))
    print('64 elapsed',time.process_time()-t)

def run(first,last):
    for i,(b,j,s,w) in enumerate(cases()):
        if not first<=i<last: continue
        start=time.process_time()
        est=np.stack([draw(w,rng(5546000+b,j,s,t),REPEATS) for t in range(2)])
        np.savez(loc('coupled',i),est=est)
        print('factorial',i,'CPU',time.process_time()-start,fingerprint(est))

if __name__=='__main__': globals()[sys.argv[1]](*map(int,sys.argv[2:]))
