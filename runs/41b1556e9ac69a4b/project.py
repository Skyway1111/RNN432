from check import *
NATIVE=ct.CDLL(str(TMP/"pair.so"))
NATIVE.pair.argtypes=[P,I,P,P,I,I,I,P,P]
NATIVE.pair.restype=None

def design(c,bins,parts,shape='equal',lower=None):
    assert bins in (2,4,6,8,10) and 1<=parts<=16
    knots=cuts(c,bins)
    if lower is not None:
        y=np.asarray(lower)
        pos=c[:,5]>0
        knots[pos,0,1:bins//2]=ndtri(.5*y[0])
        knots[pos,0,bins//2+1:-1]=ndtri(.5+(ndtr(c[pos,5])[:,None]-.5)*y[1])
    if parts==1 and shape=='equal':
        return np.ascontiguousarray(np.concatenate([knots,knots[:,1:]],1))
    intervals=np.column_stack([c[:,5:2:-1],np.full(len(c),9.)])
    l=intervals[:,:-1,None]
    h=intervals[:,1:,None]
    u=np.linspace(0,1,bins*parts+1)
    if shape=='cos': u=(1.-np.cos(u*np.pi))*.5
    if shape=='near':
        u=np.stack([1.-(1.-u)**2,(1.-np.cos(u*np.pi))*.5,u**2])
    if shape=='std':
        u=np.stack([1.-(1.-u)**1.5,(1.-np.cos(u*np.pi))*.5,u**1.5])
    t=-ndtri(ndtr(-l)*(1.-u)+ndtr(-h)*u)
    t[...,:1]=l
    t[...,-1:]=h
    assert (np.diff(t,axis=-1)>0).all()
    x=np.stack([t[...,j*bins:(j+1)*bins+1] for j in range(parts)],axis=2)
    return np.ascontiguousarray(np.concatenate([knots,x.reshape(len(c),-1,bins+1)],axis=1))

def estimate(w,c,bins=4,parts=1,shape='equal',lower=None,policy=0):
    z=design(c,bins,parts,shape,lower)
    p=np.zeros((len(c),7,3))
    cost=np.zeros((len(c),4))
    NATIVE.pair(ptr(w),len(c),ptr(c),ptr(z),bins,parts,policy,ptr(p),ptr(cost))
    assert np.isfinite(p).all() and p.min()>-1e-9 and p.max()<1+1e-8
    assert (cost[:,0]>0).all()
    return p,cost

def smoke():
    g=rng(5450001)
    for b in range(6):
        w=read_model(b)+.002*g.normal(size=432)
        c=contexts(g,32)
        for n in (4,8):
            p,cost=estimate(w,c,n)
            p2=solve(w,c,f"s{n}")[0]
            np.testing.assert_allclose(p,p2,atol=1e-11,rtol=0)
            print(NETS[b],n,"max error at 1 piece vs #2323",abs(p-p2).max())
    c=np.array([[0,8,9,3.,1.,-.6]])
    w=np.zeros(432)
    w[0]=1; w[16+16]=1; w[272+9*16:272+9*16+2]=[1,-2]
    exact=(ndtr(-2.)-ndtr(-3.))/(ndtr(-1.)-ndtr(-3.))
    for n in (4,6,8):
        for parts in (1,2,3):
            p,_=estimate(w,c,n,parts)
            np.testing.assert_allclose(p,np.tile([0,exact,0],(1,7,1)),atol=5e-11)
            p,_=estimate(np.zeros_like(w),c,n,parts)
            np.testing.assert_allclose(p,np.tile([0,0,1],(1,7,1)),atol=1e-12)
    print('single innovation and ties ok')
if __name__=='__main__': smoke()

NATIVE.inspect_pair.argtypes=[P,I,P,P,I,I,P,P,P,P,P]
NATIVE.inspect_pair.restype=None
PRIMARY=(4,2,'near',None,6)

def paired(w,c,capture=False,base=False):
    parts,shape,policy=(1,'equal',0) if base else (2,'near',6)
    z=design(c,4,parts,shape)
    p=np.zeros((len(c),7,3))
    cost=np.zeros((len(c),4))
    alt=None if base else np.zeros_like(p)
    other=None if base else np.zeros_like(cost)
    if capture: assert len(c)==1
    hidden=np.full((21,7,2,16,57),np.nan) if capture else None
    NATIVE.inspect_pair(ptr(w),len(c),ptr(c),ptr(z),parts,policy,ptr(p),ptr(cost),ptr(alt),ptr(other),ptr(hidden))
    for arr in (p,alt):
        if arr is not None: assert np.isfinite(arr).all() and arr.min()>-1e-9 and arr.max()<1+1e-8
    return p,cost,alt,other,hidden
