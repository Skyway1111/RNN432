"""Exploratory adjacent-knot challenge. Select bands without any logits."""
import math
import sys
import numpy as np
from scipy.special import ndtr,ndtri
from blind import locked
from design import D,TMP,unpack,classify,drives,inputs,digest,METHODS
from independent import Q

K=2048
IDS=[METHODS.index(i) for i in ('min','pulse','one3','one5','one7','one9','pack2','pack3','pack6','trio','stale')]
GROUPS=('blind-inside','blind-iid','exact-inside','exact-iid')


def channels(w,d,canonical=False):
    a=w[:16]
    t=-d/a
    q=np.fromiter((int(math.erfc(-v*math.sqrt(.5))*.5*Q+.5) for v in t.ravel()),np.int64,
                  count=t.size).reshape(t.shape)
    m=np.minimum(q,Q-q)
    costs=[]
    for cut in q.T:
        u=np.minimum(m,abs(q-cut[:,None]))
        left=q<cut[:,None]
        costs.append(sum(np.sort(u*v,axis=1)[:,:-2].sum(1) for v in (left,~left)))
    costs=np.array(costs).T
    c=np.lexsort((t,costs),axis=1)[:,0] if canonical else costs.argmin(1)
    rows=np.arange(len(q))
    v=q[rows,c,None]
    nz=np.zeros_like(v)
    maps=[]
    for l,h in [(nz,v),(v,nz+Q)]:
        risk=np.minimum(q-l,h-q).clip(min=0)
        keep=np.lexsort((t,-risk),axis=1)[:,:2] if canonical else np.argsort(-risk,axis=1,kind='stable')[:,:2]
        live=np.zeros_like(q,dtype=bool)
        np.put_along_axis(live,keep,True,axis=1)
        high=2*q<l+h
        on=(a>0)==high
        lo=np.max(np.where(high&~live,t,-np.inf),axis=1)
        hi=np.min(np.where(~high&~live,t,np.inf),axis=1)
        maps.append((lo,hi,live,on))
    return c,t[rows,c],costs,maps


def blind(v,low,high):
    return (v<low)|(v>high)


def stage(w,j):
    a=w[:16]
    g=np.random.default_rng([5645200,j])
    x=g.normal(size=(K,10))
    base=drives(w,x)[1]
    t=-base/a
    c,cut,cost,maps=channels(w,base)
    rows=np.arange(K)
    order=np.argsort(t,axis=1)
    u=np.take_along_axis(t,order,axis=1)
    m=(u[:,:-1]+u[:,1:])/2
    p=ndtr(u)
    gap=np.diff(p,axis=1)
    blindside=np.where(m<cut[:,None],*(blind(m,l[:,None],h[:,None]) for l,h,*_ in maps))
    records=[]
    for bad in (True,False):
        eligible=(blindside==bad)&(gap>2**-48)
        width=gap*eligible
        total=width.sum(1)
        z=g.random(K)*total
        r=(np.cumsum(width,axis=1)>z[:,None]).argmax(1)
        i,k=order[rows,r],order[rows,r+1]
        q0,q1=p[rows,r],p[rows,r+1]
        qdraw=q0+g.random(K)*(q1-q0)
        qdraw=np.maximum(np.nextafter(q0,q1),np.minimum(np.nextafter(q1,q0),qdraw))
        inside=ndtri(np.where(total>0,qdraw,.5))
        assert np.all((total==0)|((inside>t[rows,i])&(inside<t[rows,k])))
        after=base.copy()
        after[rows,i],after[rows,k]=-a[i]*t[rows,k],-a[k]*t[rows,i]
        for xc in (inside,x[:,-1]):
            y0=classify(w,base,base,xc)[0][:,IDS]
            y1=classify(w,after,base,xc)[0][:,IDS]
            records.append((total,i,k,xc,y0,y1))
    return [x,*[np.array(z) for z in zip(*records)]]


def count(w,data):
    x,mass,islot,jslot,last,pre,post=data
    a,r,o=unpack(w)
    rows=np.arange(K)
    h=np.zeros((K,16))
    for col in x[:,:9].T:
        h=np.maximum(h@r.T+col[:,None]*a,0)
    d=h@r.T
    results=[]
    for k,(p,i,j,z,y,v) in enumerate(zip(mass,islot,jslot,last,pre,post)):
        b=d.copy()
        b[rows,i]=d[rows,j]*a[i]/a[j]
        b[rows,j]=d[rows,i]*a[j]/a[i]
        def true(bias):
            q=(np.maximum(bias+z[:,None]*a,0)@o.T).argmax(1)
            m=np.maximum(bias[::32].astype(np.longdouble)+z[::32,None]*a.astype(np.longdouble),0)
            np.testing.assert_array_equal((m@o.T.astype(np.longdouble)).argmax(1),q[::32])
            return q[:,None]
        before,after=true(d),true(b)
        if k%2==0:
            # Both changed units cross the test x for every eligible conditional query.
            crossed=((d+z[:,None]*a)>0)!=((b+z[:,None]*a)>0)
            assert np.all((p==0)|(crossed.sum(1)==2))
        if k==2: assert np.all((y[:,0]==before[:,0])|(p==0))
        sw=before!=after
        anyhit=(before==y)&(after==v)
        truth=np.column_stack((x[:,:9],z)).argsort(1)[:,-2,None]
        items=[np.ones_like(y),before!=y,after!=v,sw,(y!=v),sw&anyhit,before==truth,
               after==truth,y==truth,v==truth,~anyhit]
        sums=np.empty((len(IDS),len(items)+1))
        for m,t in enumerate(items):
            sums[:,m]=p@t
        sums[:,-1]=(p>0).sum()
        results.append(sums)
    return np.stack(results)


def summarize(scores):
    w=np.random.default_rng(5644011).multinomial(len(scores),np.ones(len(scores))/len(scores),20000)/len(scores)
    w=np.vstack([np.ones(len(scores))/len(scores),w])
    print('Separate adjacent threshold exchanges on fresh prefixes. Blind means a discarded sign differs, exact means all match.')
    print('Weight by eligible interior mass. The same pair is queried at a fresh unconditional x (iid) and inside. Exclude each gap <=2^-48.')
    print('Rule | miss before after, switch, pair F1 [learner bootstrap 95%], actual and predicted changes of task accuracy')
    for key,a in zip(GROUPS,scores.transpose(1,0,2,3)):
        print(key,'eligible',int(a[:,0,-1].sum()),'of',len(a)*K,'mass',a[:,0,0].mean()/K)
        for i,method in enumerate(IDS):
            n,m1,m2,sw,guess,hit,ac,after,y,v,bad,_=a[:,i].sum(0)
            f=2*(w@a[:,i,5])/(w@(a[:,i,3]+a[:,i,4]))
            print(METHODS[method],*(f'{x:.7g}' for x in (m1/n,m2/n,sw/n,f[0],*np.quantile(f[1:],[.025,.975]),
                                                          (after-ac)/n,(v-y)/n)))


def symmetry(weights):
    def predict(v,x):
        a,r,o=unpack(v)
        b=drives(v,x)[1]
        z=x[:,-1]
        def apply(canonical):
            c,t,cost,pair=channels(v,b,canonical)
            low,high=pair
            live,on=(np.where((z>t)[:,None],r,l) for l,r in zip(low[2:],high[2:]))
            raw=b+z[:,None]*a
            y=(np.where(live,raw.clip(min=0),raw*on)@o.T).argmax(1)
            return c,cost,y
        c,cost,y=apply(False)
        np.testing.assert_array_equal(y,classify(v,b,b,z)[0][:,0])
        return c,cost,y,apply(True)[2]
    count=np.zeros(7,int)
    for j,v in enumerate(weights):
        g=np.random.default_rng([5646300,j])
        x=inputs(j,65536,0,1024)
        a,r,o=unpack(v)
        g.integers(-4,5,16)
        order=g.permutation(16)
        s=np.exp2(g.integers(-4,5,16))
        u=np.concatenate([a[order]*s,(r[np.ix_(order,order)]*s[:,None]/s).ravel(),(o[:,order]/s).ravel()])
        c,cost,y,canon=predict(v,x)
        h,other,z,canonical=predict(u,x)
        new=order[h]
        tied=cost[np.arange(len(c)),new]==cost.min(1)
        tied2=other[np.arange(len(h)),np.argsort(order)[c]]==other.min(1)
        diff=y!=z
        count+=np.array([len(x),sum(diff),sum(c!=new),sum(diff&tied&tied2),sum(diff&(c!=new)),
                         sum(canon!=canonical),sum(y!=canon)])
    print('Gauge tie audit n changes changedCut changesWithEqualCostBoth changesWithChangedCut canonicalChanges replacedByCanonical',count)


if __name__=='__main__':
    mode=sys.argv[1]
    jobs,weights,_=locked()
    weights=weights[jobs[:,1]==65536]
    if mode=='report':
        with np.load(D/'stress.npz') as z: summarize(z['scores'])
    elif mode=='tie':
        symmetry(weights)
    else:
        hashes=[]; results=[]
        for j,w in enumerate(weights):
            path=TMP/f'stress{j}.npz'
            if mode in ('before','verify'):
                data=stage(w,j)
                if mode=='before': np.savez(path,*data)
            else:
                with np.load(path) as z: data=[z[k] for k in z.files]
            hashes.append(digest(data))
            if mode!='before':
                assert hashes[j]==(D/'stress_lock.txt').read_text().splitlines()[j]
                results.append(count(w,data))
        if mode=='before':
            (D/'stress_lock.txt').write_text('\n'.join(hashes)+'\n')
        else:
            summarize(np.array(results))
            if mode=='score': np.savez_compressed(D/'stress.npz',scores=results)
            if mode=='verify':
                with np.load(D/'stress.npz') as z: np.testing.assert_array_equal(z['scores'],results)
