"""Secondary costs: shifted Sobol conditional differences and full-model MSE."""
import sys
import csv
from functools import cache
from time import process_time, perf_counter
from scipy.stats import qmc
from control import *

BUDGETS=[1_800_000,7_200_000]
SHIFT=8
REFERENCE=2**19
SUB=96
COND=[4,32,128,512]
COSTS={'A':PRICE,'R28':(28*(ADJ+200),340),'curve':(50*FWD+29000,420)}
COSTS['blend']=tuple(np.add(COSTS['R28'],COSTS['curve']))
SHRINK={'A':.5,'R28':.75,'curve':.75,'blend':.75}


@cache
def net(d,logn):
    return qmc.Sobol(d,scramble=False,rng=rng(5614000)).random_base2(logn)


def shifted(r,d,logn,rep):
    u=(net(d,logn)+r.random((rep,1,d)))%1.
    assert (u>0).all()
    return Q(u)


def accepted(w,x):
    n=x.size//10
    pad=np.pad(x.reshape(n,10),((0,-n%32),(0,0)))
    pred,lab=panel(w,pad)
    return (pred[:n]==lab[:n]).reshape(x.shape[:-1]).astype(float)


def A(w,c,z):
    a,b,r,_=anchor(w,c)
    return linear(a,b,z,.5,c.y<r)


def R(w,c,z):
    return next(ranks(w,c,z,.5,4))[1]


def curve(w,c,z):
    return spline(w,c,z,KNOTS)


METHODS={'A':A,'R28':R,'curve':curve}


def conditional(w,b,j,pilot=False):
    key=5610060 if pilot else 5614100
    r=rng([key+b,j])
    c=contexts(r.standard_normal((SUB,10)))
    z=shifted(r,7,9,2*SUB).reshape(SUB,1024,7)
    est={k:fn(w,c,z)[1] for k,fn in METHODS.items()}
    est['blend']=(est['R28']+est['curve'])/2
    y=accepted(w,c.inputs(z))
    def diff(Y,n):
        g=Y.reshape(SUB,2,512)[:,:,:n].mean(2)
        return .5*((g[:,1]-g[:,0])**2).mean()
    for count in COND:
        yield count,'sobol',count,diff(y,count)
        for tag,d in est.items():
            B,q=COSTS[tag]
            n=(FWD*count-B)//(FWD+q)
            if n>0:
                yield count,tag,n,diff(y-SHRINK[tag]*d,n)
                yield count,tag+'_plain',n,diff(y,n)
                if tag=='A':
                    yield count,tag+'_unit',n,diff(y-d,n)


def batch(w,x,tag,count):
    # Shifted net or iid normals. Extract same-condition z from the original draw.
    u=x[:,:count].reshape(-1,10)
    c=contexts(u)
    z=Q(F(u[c.i[:,None],c.free])/c.p[:,None])[:,None,:]
    m,d=METHODS[tag](w,c,z)
    return m.reshape(SHIFT,count),d.reshape(SHIFT,count)


def full(w,b,j,pilot=False):
    from az.estimators import strata
    key=5610070 if pilot else 5614200
    r=rng([key+b,j])
    sizes={k:max(BUDGETS)//v[0] for k,v in COSTS.items()}
    for mode in ('sobol','iid'):
        x=shifted(r,10,12,SHIFT) if mode=='sobol' else r.standard_normal((SHIFT,4096,10))
        est={k:batch(w,x,k,sizes[k]) for k in METHODS}
        m=sizes['blend']
        est['blend']=tuple((v[:,:m]+u[:,:m])/2 for v,u in zip(est['R28'],est['curve']))
        y=accepted(w,x[:,:max(BUDGETS)//FWD])
        for budget in BUDGETS:
            n=budget//FWD
            yield budget,mode,n,n*FWD,y[:,:n].mean(1)
            if mode=='sobol':
                p=2**(n.bit_length()-1)
                yield budget,'sobol2',p,p*FWD,y[:,:p].mean(1)
            for tag,(mu,d) in est.items():
                B,q=COSTS[tag]
                ni=budget//B
                nv=budget//(B+q+FWD)
                adj=mu[:,:ni].mean(1)
                hit=y[:,:nv].mean(1)
                cv=d[:,:nv].mean(1)
                yield budget,tag+'_'+mode+'_m',ni,ni*B,adj
                yield budget,tag+'_'+mode+'_cv',nv,nv*(B+q+FWD),hit-SHRINK[tag]*cv
                yield budget,tag+'_'+mode+'_same',nv,nv*FWD,hit
                if tag=='A':
                    yield budget,tag+'_'+mode+'_unit',nv,nv*(B+q+FWD),hit-cv
    for budget in BUDGETS:
        for rule in ('mass','switch'):
            p,charge=strata.estimate(w,budget,rule=rule)
            yield budget,rule,1,charge,np.full(SHIFT,p)


def bounds(w,b,j,pilot=False):
    key=5610080 if pilot else 5614300
    r=rng([key+b,j])
    n=2**15
    return sum(int(accepted(w,r.standard_normal((n,10))).sum()) for _ in range(REFERENCE//n))


def main(stage,out,quick=False):
    pilot=stage=='pilot'
    jobs=[(0,2,1),(5,2,2)] if pilot else list(cases())
    if quick:
        jobs=[(0,0,1),(0,0,2),(2,J,0),(5,7,2)]
    p=DIR/out
    t=perf_counter()
    start=process_time()
    with (p/(stage+'.tsv')).open('w') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        for ii,(b,j,s) in enumerate(jobs):
            w=weights(b,j,SCALES[s],pilot)
            job=(b,j,s)
            if stage=='full' or pilot:
                for budget,tag,n,charge,v in full(w,b,j,pilot):
                    assert charge<=budget and np.isfinite(v).all() and n>0
                    writer.writerow([*job,budget,tag,n,charge,*v])
            if stage=='conditional' or pilot:
                for count,tag,n,x in conditional(w,b,j,pilot):
                    writer.writerow([*job,count,tag,n,x])
            if stage=='ref' or pilot:
                truth=bounds(w,b,j,pilot)
                writer.writerow([*job,truth])
            if ii%20==0 or ii==len(jobs)-1:
                f.flush()
                print(stage,ii+1,'of',len(jobs),'cpu %.3f wall %.3f'%(process_time()-start,perf_counter()-t),flush=True)
    print(hashlib.sha256((p/(stage+'.tsv')).read_bytes()).hexdigest())


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],len(sys.argv)>3)
