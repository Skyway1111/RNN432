"""Endpoint audit by scalar counter, independent labels and float64 recurrence."""
from pathlib import Path
from functools import lru_cache
from time import process_time
import json,sys
import numpy as np

root=Path(__file__).resolve().parent
cache=root/'cache'

def scalar(trace,panel=None,k=48):
    n=0
    total=65536 if panel is None else 32768
    for j,h in enumerate(trace[:k],1):
        hp=sum(map(int,h)) if panel is None else int(h[panel])
        n=n+1 if hp*4>=3*total else 0
        if n==3:
            return (j-2)*512
    return (k-1)*512

def audit(raw):
    import report
    z=np.load(raw)
    for prefix in ('main','extra'):
        key=prefix+'_hits'
        if key not in z: continue
        h=z[key]
        for k in (38,48):
            for p in (None,0,1):
                independent=np.array([[scalar(row,p,k) for row in arms] for arms in h])
                assert np.array_equal(independent,report.times(h,k*512,p))
        print('independent clock matches',prefix,len(h)*h.shape[1]*6)
    counts=z['main_hits']
    t=np.array([[scalar(row) for row in arms] for arms in counts])
    own=t[:,1]-t[:,0]
    wrong=t[:,3]-t[:,2]
    print('recount restricted T slow-fast, wrong, net',own.mean(),wrong.mean(),(own-wrong).mean())
    print('recount P4',np.mean(counts[:,0,29].astype(int)-counts[:,1,29].astype(int))/32768)
    print('recount P1',np.mean(z['main_shifts'][:,0]-z['main_shifts'][:,2]))
    print('manual clock edge checks')
    h=np.zeros((48,2),dtype='i4')
    h[-3:]=3*32768//4
    h[0:2]=32768
    assert scalar(h)==23552 and report.times(h)==23552
    h[-2,0]-=1
    assert scalar(h)==24064 and report.times(h)==24064
    h[2]=3*32768//4
    assert scalar(h)==512 and report.times(h)==512

def logits(w,rows):
    w=w.astype('d')
    a=w[:16]
    r=w[16:272].reshape(16,16)
    o=w[272:].reshape(10,16)
    h=np.maximum(rows[:,:1]*a,0.)
    for t in range(1,10):
        h=np.maximum(rows[:,t:t+1]*a+h@r.T,0.)
    return h@o.T

def labels(rows):
    return np.argsort(rows,axis=1,stable=True)[:,-2]

def q64(w,rows):
    z=logits(w,rows)
    p=np.exp(z-z.max(1,keepdims=True))
    return 1-p[np.arange(len(rows)),labels(rows)]/p.sum(1)

def evaluate(paths,limit=18):
    z=np.load(paths)
    tests=[np.random.Generator(np.random.PCG64(s)).standard_normal((32,10,1024),dtype='f').transpose(0,2,1).reshape(-1,10).astype('d') for s in (5603000,5603001)]
    labels2=[labels(t) for t in tests]
    def exact(w,p):
        return int((np.argmax(logits(w,tests[p]),axis=1)==labels2[p]).sum())
    @lru_cache(12)
    def get(prefix,k):
        return np.load(cache/f'{prefix}{k}.npz')['w']
    for prefix in ('main','extra'):
        if prefix+'_hits' not in z: continue
        counts=z[prefix+'_hits'].astype(int)
        targets=set()
        for scores,n in [(counts[:,:,:,0],24576),(counts[:,:,:,1],24576),(counts.sum(3),49152)]:
            idx=np.argsort(abs(scores-n).ravel(),stable=True)[:limit]
            targets.update(zip(*np.unravel_index(idx,scores.shape)))
        gaps=[]; changed=[]; assessed=counts.copy()
        for k,j,t in sorted(targets):
            w=get(prefix,k)[j,t]
            hits=np.array([exact(w,p) for p in range(2)])
            c=counts[k,j,t]
            assessed[k,j,t]=hits
            gaps.extend(hits-c)
            if np.any((hits>=24576)!=(c>=24576)) or (hits.sum()>=49152)!=(c.sum()>=49152):
                changed.append((int(k),int(j),int(t+1)*512,c.tolist(),hits.tolist()))
        diffs={str(p):sum(scalar(a,p)!=scalar(b,p) for k in range(len(counts)) for a,b in zip(counts[k],assessed[k])) for p in (None,0,1)}
        print(prefix,'closest-to-threshold checkpoints',len(targets),'panel discrepancies',np.count_nonzero(gaps),'max_abs',max(map(abs,gaps)),'crossing changes',changed,'T changes if substituted',diffs)

if __name__=='__main__':
    args=sys.argv[1:]
    raw=root/'raw.npz'
    audit(raw)
    if 'float64' in args: evaluate(raw)
    print('audit CPU',round(process_time(),3))
