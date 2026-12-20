"""Post-hoc transfer check for the s1 anomaly. All eight fresh directions retained."""
from controls import *

def inputs(j,s):
    c=contexts(rng(5547102,j),1024)
    w=read_model(2)+SCALES[s]*rng(5547002,j).normal(size=432)
    return w,c

def full(w,c):
    z=design(c,4,2,'near')
    p=np.zeros((len(c),7,3))
    k=np.zeros((len(c),4))
    LIB.pair(ptr(w),len(c),ptr(c),ptr(z),4,2,3,ptr(p),ptr(k))
    assert np.isfinite(p).all() and p.min()>=-1e-8 and p.max()<=1+1e-8
    return p,k

def predict(w,c,check=False):
    use=(c[:,5]>0)&(c[:,:2].min(1)>=2)
    p,k=individual(w,c)
    a,b=p.copy(),k.copy()
    a[use],b[use]=full(w,c[use])
    if check:
        q,r=full(w,c)
        np.testing.assert_array_equal(a,q)
        np.testing.assert_array_equal(b,r)
    return np.stack([cond(p,c),cond(a,c)]),np.stack([k[:,:3].sum(1),b[:,:3].sum(1)])

def smoke():
    c=contexts(rng(5540080),128)
    w=read_model(2)+.002*rng(5540081).normal(size=432)
    start=time.process_time()
    p,k=predict(w,c,True)
    mid=time.process_time()
    y=rate(w,c,rng(5540082))
    print('128 contexts forecast with duplicate check, one reference CPU seconds',mid-start,time.process_time()-mid)
    print('means, max difference, costs, truth',p.mean(1),abs(p[0]-p[1]).max(),k.mean(1),y.mean())

def lock():
    ps=[]
    ks=[]
    for s in range(2):
        for j in range(8):
            p,k=predict(*inputs(j,s))
            ps.append(p)
            ks.append(k)
    sig=fingerprint(ps,ks)
    np.savez(TMP/'s1_lock.npz',p=ps,k=ks,sig=sig)
    print('s1 16x1024 natural contexts, methods first and all signs. Forecast+price lock',sig)

def truth():
    with np.load(TMP/'s1_lock.npz') as z: a=dict(z)
    assert fingerprint(a['p'],a['k'])==a['sig']
    y=[]
    for s in range(2):
        for j in range(8):
            w,c=inputs(j,s)
            y.append([rate(w,c,rng(5547202,j,s,t)) for t in range(2)])
    np.savez_compressed(TMP/'s1.npz',**a,y=y)
    report(1)

def report(fresh=0):
    with np.load((TMP if fresh else HERE)/'s1.npz') as z:
        p,k,y=z['p'],z['k'],z['y']
        assert fingerprint(p,k)==z['sig']
    print('s1 transfer, exploratory. Comparison uses two projections, same two physical halves, no grid.')
    print('scale j method(first,all) pairs: D, context SE, D² distinct contexts, conditional MSE, contribution to D from U>0, MAC/context')
    hi=np.array([inputs(j,0)[1][:,5]>0 for j in range(8)]*2)
    e=p-y.mean(1,keepdims=True)
    n=e.shape[-1]
    d=(e.sum(2)**2-(e**2).sum(2))/(n*(n-1))
    v=((p-y[:,0,None])*(p-y[:,1,None])).mean(2)
    stats=[e.mean(2),e.std(2,ddof=1)/np.sqrt(n),d,v,(e*hi[:,None]).mean(2),k.mean(2)]
    for s in range(2):
        for j in range(8):
            print(SCALES[s],j,*[a[8*s+j].tolist() for a in stats])
        sl=slice(s*8,s*8+8)
        print('mean',SCALES[s],*[a[sl].mean(0).tolist() for a in stats])
        print('count |D|>.002', (abs(stats[0][sl])>.002).sum(0),'fraction D² removed',1-d[sl,1].mean()/d[sl,0].mean())

        r=d[sl].sum(0)-d[sl]
        mac=k[sl].mean((0,2))
        print('all / first price, D²-times-price, conditional MSE-times-price',
              mac[1]/mac[0],np.prod([mac[1]/mac[0],d[sl,1].mean()/d[sl,0].mean()]),
              mac[1]*v[sl,1].mean()/(mac[0]*v[sl,0].mean()))
        print('excluding each direction, fraction D² removed',1-r[:,1]/r[:,0])
        print('signed all-first D shift', (p[sl,1]-p[sl,0]).mean(1))
    print('paired .002 minus .004 conditional MSE',v[:8]-v[8:])

def audit():
    with np.load(TMP/'s1.npz') as z:
        w,c=inputs(7,0)
        p,k=predict(w,c,check=True)
        np.testing.assert_array_equal(p,z['p'][7])
        np.testing.assert_array_equal(k,z['k'][7])
        for t in (0,1):
            g=rng(5547202,7,0,t)
            a,_,x=sample(w,c[:64],PER,g,gates=False,return_x=True)
            b,_=independent(w,c[:64],np.full((64,3),PER),x)
            np.testing.assert_array_equal(a,b)
            y=np.r_[cond(b,c[:64]),rate(w,c[64:],g)]
            np.testing.assert_array_equal(y,z['y'][7,t])
            print('s1 j=7 .002 exact forecast and all-reference replay, NumPy decisions',len(x),'signed D by policy, half',t,(p-y).mean(1))
    report(1)

if __name__=='__main__': globals()[sys.argv[1]]()
