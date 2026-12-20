"""Independent arithmetic and numerical audits of stored forecasts and references."""
import math
from reference import *
from score import measures

def audit_law(z):
    c,x,names,q=[z[k] for k in ('c','x','names','q')]
    F=ndtr(c[:,5])
    R=ndtr(-c[:,4])/(1-F)
    T=ndtr(-c[:,3])/ndtr(-c[:,4])
    np.testing.assert_allclose(np.column_stack([F,np.sqrt(1-R),np.sqrt(1-T)]),x,atol=5e-14,rtol=0)
    np.testing.assert_allclose(z['mass'],np.column_stack([1-R,R*(1-T),R*T]),atol=5e-15,rtol=0)
    for name,row in zip(names,q):
        if name not in ('base','R','T','RT','sparse','negative','positive','F'): continue
        for neg in (0,1):
            n=(2+(name in ('negative','F'))) if neg else (3+(name in ('positive','F')))
            for k in range(2*n):
                exact=sum((-1)**i*math.comb(3,i)*.5**(7+k+i)/(7+k+i) for i in range(4))*840
                if not neg: exact=math.prod((7+i)/(11+i) for i in range(k))-exact
                np.testing.assert_allclose(row@((F**k)*((F<.5)==neg)),exact,atol=3e-14,rtol=0)
        for k in range(1,7):
            if k<=3 or name in ('R','RT','sparse'):
                np.testing.assert_allclose(row@(R**k),2/(2+k),atol=3e-14,rtol=0)
            if k<=3 or name in ('T','RT','sparse'):
                np.testing.assert_allclose(row@(T**k),1/(1+k),atol=3e-14,rtol=0)
    print('Independent Beta F truncated monomials, R/T powers, band masses, knot inversion passed')

def stored(z):
    audit_law(z)
    a=measures(z)
    # Scalar accumulation on different axes, with placement counts explicitly enumerated.
    m=np.bincount(PLACES[:,2])[2:]
    maxdiff=0.
    for i,(b,j,s) in enumerate(z['model']):
        np.testing.assert_array_equal(z['w'][i],read_model(b)+SCALES[s]*rng(5541000+int(b),int(j)).normal(size=432))
        prob=z['mass']
        p=np.sum(z['by_k'][i]*m[None,:,None]*prob[:,None,:],(1,2))/240
        g=np.sum(z['counts'][i]*prob[None,:,None,:],(2,3))/(1680*DRAWS)
        for k,row in enumerate(z['q']):
            x=math.fsum(p*row)
            y=[math.fsum(v*row) for v in g]
            ref=z['raw'][i]/RAW
            e=np.array([x,*y,(x-ref[0])*(x-ref[1]),(x-y[0])*(x-y[1]),(y[0]-ref[0])*(y[1]-ref[1])])
            other=[a['p'][i,k],*a['g'][i,k],a['total'][i,k],a['d'][i,k],a['o'][i,k]]
            maxdiff=max(maxdiff,max(abs(e-other)))
        sparse=a['p'][i,list(z['names']).index('sparse')]
        np.testing.assert_allclose(sparse,a['p'][i,1]+a['p'][i,2]-a['p'][i,0],atol=3e-14,rtol=0)
    assert maxdiff<2e-14
    print('Scalar independent all rules, split products, model seeds, sparse identity. Max absolute discrepancy',maxdiff)

def replay(z,deep):
    i=0
    c,w=z['c'],z['w'][i]
    base=np.flatnonzero(z['q'][0])
    ids=base if deep else base[::17]
    t=time.process_time()
    p,work=forecast(w,c[ids],LIB)
    expected=z['by_k'][i,ids]
    got=np.stack([p[:,PLACES[:,2]==k].mean((1,2)) for k in range(2,10)],1)
    np.testing.assert_allclose(got,expected,atol=1e-10,rtol=0)
    print('Parent shared unoptimized base replay nodes',len(ids),'max probability and MAC discrepancies',abs(got-expected).max(),abs(work[:,:3]-z['work'][i,ids,:3]).max())
    if deep:
        m=z['mass'][ids]
        total=(p.mean((1,2))*m).sum(1)@z['q'][0,ids]
        assert abs(total-measures(z)['p'][0,0])<1e-12
        print('Complete 80-node baseline replay, p',total,'CPU',time.process_time()-t)
    # Resolve the placement and slot tree directly by the parent's per-placement entry point.
    allrows=np.column_stack([np.tile(PLACES,(2,1)),np.repeat(c[ids[[0,-1]],3:],240,0)])
    exact=individual(w,allrows)[0]
    delta=abs(exact-p[[0,-1]].reshape(-1,7,3)).max()
    assert delta<1e-10
    print('Unshared full-placement check 10080 strata max',delta)
    r=rng(5549000)
    u=r.permutation(16)
    d=np.exp(r.normal(size=16))
    ww=np.r_[w[:16][u]*d,(w[16:272].reshape(16,16)[u][:,u]*d[:,None]/d).ravel(),
             (w[272:].reshape(10,16)[:,u]/d).ravel()]
    perm=forecast(ww,c[ids[[0,-1]]])[0]
    np.testing.assert_allclose(perm,p[[0,-1]],atol=1e-8,rtol=0)
    print('Hidden permutation and positive rescaling max',abs(perm-p[[0,-1]]).max())
    if deep:
        h,y=reference(0,w,c,0,0,1)
        assert fingerprint(h,y)==z['raw_hash'][0]
        np.testing.assert_array_equal(y,z['raw'][0])
        expected=z['counts'][0]
        hit=np.stack([h[:,:,PLACES[:,2]==k].sum((2,3)) for k in range(2,10)],2)
        np.testing.assert_array_equal(hit,expected)
        print('Full physical and raw replay bitwise, direct hits',y,'CPU since start',time.process_time()-t)
    h=physical(w,c[:2],DRAWS,rng(5542000,0,1,0),True)
    hit=np.stack([h[:,PLACES[:,2]==k].sum((1,2)) for k in range(2,10)],1)
    np.testing.assert_array_equal(hit,z['counts'][0,0,:2])
    print('Independent NumPy decisions checked',h.size*DRAWS)
    x=rng(5549001).normal(size=(10,4096))
    for w in z['w']:
        pp,yy=classify(w,x)
        validate(w,x,pp,yy)
    print('All primary models NumPy iid labels and decisions',len(z['w'])*len(yy))

def run(mode):
    path=TMP if mode=='deep' else HERE
    with np.load(path/'measurements.npz') as f: z=dict(f)
    with np.load(path/'lower.npz') as f: lo=dict(f)
    stored(z)
    stored(lo)
    replay(z,mode=='deep')

if __name__=='__main__': run(sys.argv[1])
