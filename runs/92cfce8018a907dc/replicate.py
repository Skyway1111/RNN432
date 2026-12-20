"""Independent all-model raw check and a Householder calculation of the information ceiling."""
import csv
from time import perf_counter,process_time
from times import native
from control import *


def readout(w,x,y):
    a,R,O=unpack(w)
    out=[]
    for i in range(0,len(x),16384):
        u=x[i:i+16384]
        h=np.zeros((len(u),16))
        for v in u.T:
            h=np.maximum(0.,np.outer(v,a)+h@R.T)
        out.append((h@O.T).argmax(1)==y[i:i+16384])
    return np.concatenate(out).astype(float)


def check(job,expected):
    b,j,s=job
    w=weights(b,j,SCALES[s])
    v=rng([5612000+b,j]).standard_normal((N,10))
    loc=v.argsort(1)
    i=np.arange(N)
    T=v[i,loc[:,-3]]
    label=loc[:,-2].astype(np.int32)
    free=np.sort(loc[:,:7],axis=1)
    x=v.copy()
    z=rng([5613000+b,j]).standard_normal((N,REPS,7))
    z0=np.zeros_like(x)
    p=F(T)[:,None]
    middle=Q(.5*p)
    x[i[:,None],free]=middle
    dx=np.zeros_like(x)
    dx[i[:,None],free]=p*np.exp(.5*middle**2)
    z0[i[:,None],free]=z[:,0]
    a,beta,d=native(w,(x.T.copy(),dx.T.copy(),z0.T.copy(),label))
    beta=beta[i[:,None],free]
    actual=np.broadcast_to(x[:,None,:],(N,REPS,10)).copy()
    actual[i[:,None,None],np.arange(REPS)[:,None],free[:,None,:]]=Q(p[:,None]*F(z))
    Y=readout(w,actual.reshape(-1,10),np.repeat(label,REPS)).reshape(N,REPS)
    scale=np.linalg.norm(beta,axis=1)
    h=F((a[:,None]+(z*beta[:,None,:]).sum(2))/(.5*scale[:,None]))
    m=F(a/np.sqrt(1.25*scale**2))
    np.testing.assert_allclose(d,h[:,0]-m,atol=5e-10)
    py=Y.mean(1);ph=h.mean(1)
    v=(REPS/(REPS-1))*np.mean(py*(1.-py))
    total=py.mean()-(py.sum()**2-np.dot(py,py))/(N*(N-1))
    t=np.mean(((Y*h).sum(1)-REPS*py*ph)/(REPS-1))
    g=np.mean(((h*h).sum(1)-REPS*ph**2)/(REPS-1))
    errors=[abs(expected[k]-a0) for k,a0 in [('truth',py.mean()),('total',total),('within',v),('hvar',g),('cov',t)]]
    assert max(errors)<2e-10,(job,errors)
    return errors


def ceiling(job):
    b,j,s=job
    w=weights(b,j,SCALES[s])
    r=rng([5619000+b,j])
    c=contexts(r.standard_normal((1024,10)))
    a,g,_,_=anchor(w,c)
    beta=g/np.linalg.norm(g,axis=1)[:,None]
    # A reflection mapping e1 into beta maps shared coordinate 1 into shared beta projection.
    v=beta.copy()
    v[:,0]-=1.
    denom=np.linalg.norm(v,axis=1)
    v/=np.where(denom==0,1.,denom)[:,None]
    q=r.standard_normal((2,c.n,16,7))
    q[1,:,:,0]=q[0,:,:,0]
    target=q[0,:,:,0].copy()
    q-=2*v[None,:,None,:]*(q*v[None,:,None,:]).sum(axis=-1,keepdims=True)
    both=(q*beta[None,:,None,:]).sum(-1)
    np.testing.assert_allclose(both[0],target,atol=2e-11)
    np.testing.assert_allclose(both[1],target,atol=2e-11)
    y=np.array([np.equal(*panel(w,c.inputs(z))) for z in q],float)
    tc=y-y.mean(axis=2,keepdims=True)
    return np.mean(tc[0]*tc[1]),np.mean(tc*tc)


def main(where,mode):
    start=process_time();t=perf_counter()
    p=DIR/where
    jobs=list(cases())
    if mode=='quick':
        jobs=[(0,0,1),(0,0,2),(2,J,0),(5,7,2)]
    with (p/'moments.tsv').open() as f:
        old={tuple(int(r[x]) for x in ['base','j','s']):{k:float(v) for k,v in r.items() if k!='key'}
             for r in csv.DictReader(f,delimiter='\t') if r['key']=='A'}
    with (p/'replicate.tsv').open('w') as f:
        wr=csv.writer(f,delimiter='\t',lineterminator='\n')
        wr.writerow(['b','j','s','p','total','within','hvar','cov','shared','variance'])
        for k,job in enumerate(jobs):
            wr.writerow([*job,*check(job,old[job]),*ceiling(job)])
            if k%40==0 or k+1==len(jobs):
                print('replicate',k+1,'of',len(jobs),'CPU %.2f wall %.2f'%(process_time()-start,perf_counter()-t),flush=True)


if __name__=='__main__':
    import sys
    main(sys.argv[1],sys.argv[2])
