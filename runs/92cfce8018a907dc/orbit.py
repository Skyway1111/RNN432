"""Remove rank-branch variation within a small, exactly uniform orbit."""
import csv
from time import process_time,perf_counter
import sys
from study import stats
from control import *

A=np.arange(7)[::-1]
B=np.array([2,5,0,3,6,1,4])
GROUP=np.stack([np.arange(7),A,B,A[B]])
assert np.array_equal(A[B],B[A]) and np.array_equal(B[B],np.arange(7))
POWER=np.arange(7,0,-1)
K=4


def unravel(u,bins=K):
    order=np.argsort(-u,axis=1)
    sorted_u=np.take_along_axis(u,order,axis=1)
    ratios=sorted_u.copy()
    ratios[:,1:]/=sorted_u[:,:-1]
    frac=ratios**POWER
    box=np.minimum((bins*frac[:,0]).astype(int),bins-1)
    frac[:,0]=bins*frac[:,0]-box
    return order,box,Q(frac)


def assemble(c,order,box,w=None,bins=K):
    frac=np.full(order.shape,.5) if w is None else F(w)
    frac[:,0]=(box+frac[:,0])/bins
    pu=c.p[:,None]*np.cumprod(frac**(1./POWER),axis=1)
    v=Q(pu)
    low=np.empty_like(v)
    low[c.i[:,None],order]=v
    return c.assemble(low),pu,v


def anchor_rank(w,c,o,box,bins=K):
    x,p,v=assemble(c,o,box,bins=bins)
    a,g,rv,_=score(w,x,c.y,True)
    free=np.take_along_axis(c.free,o,axis=1)
    d=np.take_along_axis(g,free,axis=1)*p*np.exp(.5*v**2)
    beta=np.cumsum(d[:,::-1],axis=1)[:,::-1]*(2./POWER)
    beta[:,0]/=1+2*box
    return a,beta


def trial(w,c,z,e,bins=K):
    n,r=z.shape[:2]
    y=np.equal(*panel(w,c.inputs(z))).astype(float)
    out={'v':y.var(1,ddof=1).mean(),'total':y.mean(1).var(ddof=1)+(1.-1/r)*y.var(1,ddof=1).mean()}
    cc=Context(*(np.repeat(v,r,axis=0) for v in c))
    order,box,v=unravel(F(z.reshape(-1,7)),bins)
    inv=assemble(cc,order,box,v,bins)[0]
    np.testing.assert_allclose(inv,c.inputs(z).reshape(-1,10),atol=1e-10)
    m=[];cheap=[];truth=[]
    for g,perm in enumerate(GROUP):
        o=order[:,perm]
        b=box^([0,bins-1,bins//2,(bins-1)^(bins//2)][g])
        a,beta=anchor_rank(w,cc,o,b,bins)
        s=norm(beta)
        m.append(probit(a,s*np.hypot(1.,.5)))
        cheap.append(F(a))
        if g==0:
            inner=probit(a+np.einsum('ij,ij->i',beta,v),.5*s)-m[0]
            truth.append(y.ravel())
        else:
            x=assemble(cc,o,b,e[g-1].reshape(-1,7),bins)[0]
            truth.append(np.equal(*panel(w,x)).astype(float))
        if g in (0,1,3):
            def collect(name,resid):
                d=resid.reshape(n,r)
                out[name+'_center']=d.mean()
                out[name+'_gain']=out['v']-(y-d).var(1,ddof=1).mean()
                out[name+'_cov']=((y-y.mean(1,keepdims=True))*d).sum(1).mean()/(r-1)
                out[name+'_var']=d.var(1,ddof=1).mean()
            if g==0:
                collect('inner',.65*inner)
                continue
            k=str(g+1)
            exact=m[0]-np.mean(m,axis=0)
            simple=cheap[0]-np.mean(cheap,axis=0)
            collect('equal'+k,inner+exact)
            collect('both'+k,.65*inner+.85*exact)
            collect('light'+k,.65*inner+.85*simple)
            collect('outer'+k,.85*simple)
            avg=np.mean(truth,axis=0).reshape(n,r)
            out['hits'+k]=avg.var(1,ddof=1).mean()
            out['hits'+k+'_offset']=(avg-y).mean()
    return out


def main(where,pilot=False,quick=False):
    jobs=list(cases())
    if pilot:
        jobs=[(b,3,s) for b in range(6) for s in [1,2]]
    elif quick:
        jobs=[(0,0,1),(0,0,2),(2,J,0),(5,7,2)]
    p=DIR/where/('orbitpilot.tsv' if pilot else 'orbit.tsv')
    start=process_time();t=perf_counter()
    with p.open('w') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        for i,(b,j,s) in enumerate(jobs):
            w=weights(b,j,SCALES[s],pilot)
            r=rng([(5616700 if pilot else 5616800)+b,j])
            c=contexts(r.standard_normal((512,10)))
            z=r.standard_normal((512,16,7))
            e=r.standard_normal((3,*z.shape))
            row=trial(w,c,z,e)
            if not i:
                writer.writerow(['b','j','s',*row])
            writer.writerow([b,j,s,*row.values()])
            if i%40==0 or i+1==len(jobs):
                print('orbit',i+1,'of',len(jobs),'CPU %.2f wall %.2f'%(process_time()-start,perf_counter()-t),flush=True)
    print(hashlib.sha256(p.read_bytes()).hexdigest())


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2]=='pilot',sys.argv[2]=='quick')
