"""Held panels. Weighted quartet sampler adapted from threshold-origin 2f3cbf16."""
import sys
from time import monotonic
from scipy.special import ndtr,ndtri
from az.native import F64,INT,kernel
from spec import *

METRICS=('hit','ce','peakCE','gap2','var','flip','fix','harm','wrong','last',
         'L2','Hhit','Hlast','Hce','Hmin','veto','L','Hgap2','Hflip','far2',
         'early2','earlyhit','earlyCE','earlyMin','earlyflip','Ihit','Ice','Iflip','max','tie',
         'Y','pair','sign','D','D2','peakL','lastMinusBest','buried','toMax','toLast','fromLast','ce10')

def panel(key,n=8192,q=4096):
    rng=np.random.default_rng(key)
    x=rng.standard_normal((n,10))
    if not q:
        return x
    chunks=[]
    need=q
    while need:
        u=rng.standard_normal((need+max(16,need//64),10))
        idx=np.arange(len(u))
        m=u.argmax(1)
        u[idx,m],u[:,9]=u[:,9].copy(),u[idx,m]
        b,a=u[:,:9].argsort(1)[:,-2:].T
        use=ndtr(-u[idx,a])*rng.random(len(idx))<ndtr(u[idx,b])
        chunks.append(u[use][:need])
        need-=len(chunks[-1])
    u=np.concatenate(chunks)
    i=np.arange(q)
    b,a=u[:,:9].argsort(1)[:,-2:].T
    v=ndtri(ndtr(u[i,b])*rng.random(q))
    rows=np.repeat(u[:,None],4,1)
    rows[:,1::2,9]=v[:,None]
    rows[i,2:,a],rows[i,2:,b]=rows[i,2:,b],rows[i,2:,a]
    assert np.all(rows[:,0,9]>u[i,a]) and np.all(v<u[i,b])
    return np.concatenate((x,rows.reshape(-1,10)))

def evaluate(w,x,n):
    q=(len(x)-n)//4
    assert n%32==q%8==0 and w.ndim==2 and w.shape[1]==432
    fn=kernel(__file__,'measure',(INT,INT,INT,F64,F64,F64),
              '-march=native','-mprefer-vector-width=512','-fopenmp-simd')
    out=np.zeros((len(w),len(METRICS)))
    assert len(METRICS)==42
    fn(len(w),n,q,np.ascontiguousarray(w,float),np.ascontiguousarray(x.T,float),out)
    return out

def allstarts(stage,age,rep,parts):
    bad=stage=='bad'
    dev=stage=='dev'
    frames=range(6) if bad else (0,2,4)
    for part in parts:
        tic=monotonic()
        name=f'{stage}{part}_{age}_{rep}'
        w=read(name)['w']
        if dev: w=w[:4]
        out=[]
        for k,row in enumerate(w):
            i=part*GROUP+k
            key=DEV+400+i if dev else START+3000+rep*1000+i
            x=panel(key,8192,0 if bad else 4096)
            results=[]
            for l in frames:
                vals=evaluate(row[l,:1] if l==0 and not bad else row[l],x,8192)
                results.append(np.broadcast_to(vals,(w.shape[2],len(METRICS))))
            out.append(np.stack(results))
        arr=np.stack(out)
        save('metric'+name,val=arr)
        print('scored',name,arr.shape,'time',monotonic()-tic,'nonfinite',np.sum(~np.isfinite(arr)))

if __name__=='__main__':
    stage,age,rep,*parts=sys.argv[1:]
    allstarts(stage,int(age),int(rep),list(map(int,parts)) or ([0] if stage=='dev' else range(N//GROUP)))
