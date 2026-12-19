"""Exploratory finite-step failures. All branch substitutions are on the forward pass only."""
from math import comb
import sys,time
from report import data,boot,f1,band,fmt,ratio,sign
from study import *

DOSE=(.0001,.001,.01,.05,.1,.25,.5,1.,2.,4.)
ALTS=['true','L','cap','top2','half','jump','jump2']
SITES=['earlier-input','earlier-R','last-input','last-R','readout']
MASKS=np.arange(32)
FIELDS=[0,1,2,4,6,8,10,12,14,16,18,19,20,21]

def repair(p,step):
    a,r,o=unpack(step,p.d)
    v=e=second=p.zero
    for j,t in enumerate(p.x.T):
        h=p.h[j]
        z=h@p.r.T+t[:,None]*p.a
        dz=v@p.r.T+h@r.T+t[:,None]*a
        active=z>0
        # One correction from the local preactivation; never feed repaired values to the masks.
        jump=np.maximum(z+dz,0)-active*(z+dz)
        e=(e@p.r.T)*active+jump
        second=(second@p.r.T+v@r.T)*active
        v=dz*active
    value=p.b+v@p.r.T+p.h[-1]@r.T
    def frame(delta): return p.params(p.w+step),value+delta,0,p.zero
    return frame(e@p.r.T),frame((e+second)@p.r.T+v@r.T)

def hybrids(p,step,approx=False):
    a,r,o=unpack(step,p.d)
    heads=[]
    for k in range(4):
        q=p.w.copy()
        if k&1: q[:p.d]+=a
        if k&2: q[p.d:p.d*(p.d+1)]+=r.ravel()
        if approx:
            v=p.zero
            for j,t in enumerate(p.x.T):
                v=(v@p.r.T+(p.h[j]@r.T if k&2 else 0)+(t[:,None]*a if k&1 else 0))*(p.h[j+1]>0)
            heads.append(p.h[-1]+v)
        else: heads.append(p.advance(q)[0][-1])
    for k in MASKS:
        h=heads[k%4]
        b=h@p.r.T
        if k&8: b=b+(p.h[-1] if approx else h)@r.T
        params=np.r_[p.a+(a if k&4 else 0),(p.o+(o if k&16 else 0)).T.ravel()]
        yield params,b,0,p.zero

def row(g,i,size):
    f,z=dataref(g)
    w=raw(g)[0][i,0].astype(float)
    step=z['delta'][i]
    p=Prefix(w,draw(g,i,7,size),sz(g)[0])
    scaled=[]; measures=[]
    for t in DOSE:
        dz=t*step
        actual,changed=p.full(dz)
        l=p.linear(dz)
        models=[p.base,actual,l,variant(l,3),variant(l,4),p.secant(dz),*repair(p,dz)]
        scores,parts=p.sweep(models)
        event=scores[0,:,2]-scores[1,:,3]
        rawG=parts[2,:,:4].sum(1)
        real=scores[0,:,0]
        # Repeated absolute scores and derivatives check the limit at zero displacement.
        scaled.append(scores.mean(1))
        measures.append(np.r_[np.mean(abs(real)),np.mean(abs(rawG-real)),np.mean(abs(rawG)),
                        changed.mean(),event[changed].sum()/size,event[~changed].sum()/size,
                        np.mean(abs(scores[:,:,0]-real),axis=1)])
    z=[]
    for v,islinear in ((step,False),(step,True),(f['steps'][i,0],True)):
        scores,_=p.sweep([p.base,p.base,*hybrids(p,v,islinear)])
        z.append(scores[1:].mean(1)[:,FIELDS])
    # Prospective state recurrence vs finite-step gate correction.
    true=p.full(step)[0]
    dz=f['steps'][i,0]
    start=[p.linear(dz),*repair(p,dz),p.secant(dz),p.full(dz)[0]]
    ahead=p.sweep([p.base,true,*start])[0].mean(1)
    return np.array(scaled),np.array(measures),np.array(z),ahead

@lru_cache(None)
def dataref(g): return data(g,'forecast'),data(g,'live')

def run(g,count,size):
    start=time.monotonic()
    records=[]
    for i in range(count):
        records.append(row(g,i,size))
        if i==0 or (i+1)%16==0: print(g,'dose and use attribution',i+1,'elapsed',round(time.monotonic()-start,2))
    save(HOME/f'path{g}.npz' if count==128 else TMP/f'path{g}.npz',
         **dict(zip(('dose','diag','use','prospective'),map(np.stack,zip(*records)))),
         size=np.array(size))

def shapley(x):
    coeff=np.zeros((5,32))
    for j in range(5):
        for k in range(32):
            if (k>>j)&1: continue
            v=1/(5*comb(4,k.bit_count()))
            coeff[j,k]-=v
            coeff[j,k+2**j]+=v
    value=coeff@x
    np.testing.assert_allclose(value.sum(-2),x[...,-1,:]-x[...,0,:],atol=1.e-12)
    return value

def report(g):
    a=data(g,'path')
    n=len(a['use'])
    B=boot(n,5209940+g)
    print('Exploratory, independent panel j=7, size',a['size'],'n',n,'g',g)
    print('Scale switch fraction-new-slot rank3 absG rawerr/0 changed-gates missedL-on-changed F1',ALTS,
          'and their prefix G MAE / zero')
    for t,y,u in zip(DOSE,a['dose'].mean(0),a['diag'].mean(0)):
        print(t,fmt(np.r_[y[0,2],y[0,12]/y[0,2],y[0,10]/y[0,2],u[0],u[1]/u[0],u[3],u[4]/(u[4]+u[5]),f1(y),u[6:]/u[0]]))
    print('F1 conditional 1x and prospective, with gate error repair')
    for x,names in [(a['dose'][:,DOSE.index(1.)],ALTS), (a['prospective'],['true','L','jump','jump2','half','endpoint'])]:
        y=(B@x[:,:,2:4].reshape(n,-1)).reshape(len(B),len(names),2)
        F=ratio(2*y[...,1],y[...,0]+y[:,:1,0])
        for j,name in enumerate(names):
            print(name,band(F[:,j]),'vs L',band(F[:,j]-F[:,1]))
    raw=a['use']
    v=shapley(raw)
    print('Forward substitutions only, averaging 120 orders. Path effects can be negative.')
    print('Absolute G and changed-mass effects as shares of pooled total. Terms align by index',SITES)
    for kind in (2,4,6,8,10,12,14,16,21):
        k=FIELDS.index(kind)
        denom=B@raw[:,0,-1,k]
        if not denom[0]: continue
        print(METRICS[kind],'mean',denom[0],*[band(ratio(B@v[:,0,t,k],denom)) for t in range(5)])
    for kind in (0,1,2,21):
        k=FIELDS.index(kind)
        print('mean signed attribution, mean abs at start level; sign conditional L, prospective L; MAE/zero',METRICS[kind])
        for t in range(5):
            y,c,e=v[:,:,t,k].T
            print(SITES[t],fmt([y.mean(),abs(y).mean(),sign(y,c).mean(),sign(y,e).mean(),
                                 abs(y-c).mean()/abs(y).mean(),abs(y-e).mean()/abs(y).mean()]))
    print('Order sensitivity. Alone / total, last / total, mean / total for switch')
    k=FIELDS.index(2)
    y=raw[:,0,:,k].mean(0)
    for t in range(5):
        print(SITES[t],fmt([y[2**t]/y[-1],1-y[31-2**t]/y[-1],v[:,0,t,k].mean()/y[-1]]))

if __name__=='__main__':
    if sys.argv[1]=='report':
        for g in sys.argv[2:]: report(int(g))
    else: run(*map(int,sys.argv[1:]))
