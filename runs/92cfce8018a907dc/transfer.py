"""Fresh model noises and whole-law cost check for the cheap paired rank control."""
from time import process_time,perf_counter
import sys
import csv
from orbit import A as REV, unravel,assemble,anchor_rank
from risk import accepted,shifted,REFERENCE,BUDGETS,SHIFT
from control import *

BILL=12960
PAIR=6300
PLAIN=2930


def rotate(w,c,z):
    # One realized-branch adjoint and one reflected margin, no branch enumeration.
    o,k,v=unravel(F(z))
    a,b=anchor_rank(w,c,o,k)
    m,d=linear(a,b,v[:,None,:],.5)
    xr=assemble(c,o[:,REV],3-k)[0]
    ar=score(w,xr,c.y)
    return .65*d[:,0]+.425*(F(a)-F(ar))


def anti(c,z):
    o,k,v=unravel(F(z))
    return assemble(c,o[:,REV],3-k,-v)[0]


def phi(w,c):
    q=np.broadcast_to(Q(c.p[:,None]*.5),(c.n,7))
    return F(score(w,c.assemble(q),c.y))


def same(c,z):
    return c.assemble(Q(c.p[:,None]*F(z)))


def predict(w,b,j,pilot):
    r=rng([(5618500 if pilot else 5618200)+b,j])
    n=max(BUDGETS)//FWD
    for name in ('iid','sobol'):
        x=r.standard_normal((SHIFT,4096,10)) if name=='iid' else shifted(r,10,12,SHIFT)
        x=x[:,:n]
        c=contexts(x.reshape(-1,10))
        z=Q(F(x.reshape(-1,10)[c.i[:,None],c.free])/c.p[:,None])
        y=accepted(w,x)
        def partial(f,cost):
            count=max(BUDGETS)//cost
            ids=np.arange(len(z)).reshape(SHIFT,n)[:,:count].ravel()
            return f(Context(*(v[ids] for v in c)),z[ids]).reshape(SHIFT,count)
        cv=partial(lambda c,z:rotate(w,c,z),BILL)
        alt=partial(lambda c,z:accepted(w,anti(c,z)),PAIR)
        mean=partial(lambda c,z:phi(w,c),PLAIN)
        for B in BUDGETS:
            m=B//BILL
            k=B//PAIR
            yield name,B,'hit',B//FWD,y[:,:B//FWD].mean(1)
            yield name,B,'cv',m,(y[:,:m]-cv[:,:m]).mean(1)
            yield name,B,'same',m,y[:,:m].mean(1)
            yield name,B,'pair',k,.5*(y[:,:k]+alt[:,:k]).mean(1)
            yield name,B,'phi',B//PLAIN,mean[:,:B//PLAIN].mean(1)


def evaluate(w,b,j,pilot):
    r=rng([(5618600 if pilot else 5618100)+b,j])
    n,rep=512,16
    c=contexts(r.standard_normal((n,10)))
    z=r.standard_normal((n*rep,7))
    cc=Context(*(np.repeat(v,rep,axis=0) for v in c))
    d=rotate(w,cc,z).reshape(n,rep)
    x=same(cc,z)
    y=accepted(w,x).reshape(n,rep)
    q=accepted(w,anti(cc,z)).reshape(n,rep)
    a=accepted(w,same(cc,-z)).reshape(n,rep)
    within=lambda h:h.var(1,ddof=1).mean()
    v=within(y)
    total=v*(1-1/rep)+y.mean(1).var(ddof=1)
    return dict(v=v,total=total,gain=v-within(y-d),center=d.mean(),
                pair=within((y+q)*.5),anti=within((y+a)*.5),dpair=(q-y).mean(),danti=(a-y).mean())


def main(phase,where,quick=False):
    pilot=phase=='pilot'
    jobs=[k for k in cases() if k[2]]
    if pilot:
        jobs=[(0,2,1),(5,2,2)]
    elif quick:
        jobs=[(0,0,1),(0,0,2),(2,7,1),(5,7,2)]
    p=DIR/where/('transfer_'+phase+'.tsv')
    start=process_time(); t=perf_counter()
    with p.open('w') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        for i,(b,j,s) in enumerate(jobs):
            kw=(5618400 if pilot else 5618000)+b
            w=W[b]+SCALES[s]*rng([kw,j]).standard_normal(432)
            if pilot or phase=='pred':
                for mode,B,label,n,v in predict(w,b,j,pilot):
                    assert np.isfinite(v).all()
                    writer.writerow([b,j,s,mode,B,label,n,*v])
            if pilot or phase=='truth':
                scores=evaluate(w,b,j,pilot)
                r=rng([(5618700 if pilot else 5618300)+b,j])
                correct=sum(int(accepted(w,r.standard_normal((2**15,10))).sum()) for _ in range(REFERENCE//2**15))
                writer.writerow([b,j,s,correct,*scores.values()])
            if i%32==0 or i+1==len(jobs):
                print(phase,i+1,'of',len(jobs),'CPU %.2f wall %.2f'%(process_time()-start,perf_counter()-t),flush=True)
    print(hashlib.sha256(p.read_bytes()).hexdigest())


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],len(sys.argv)>3)
