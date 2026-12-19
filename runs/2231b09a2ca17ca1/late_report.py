"""Prospective retention and exceptions after returning to ordinary Gaussian training."""
from late import *
from assay import active,Panel,ROLEKEYS,DECISION
from crossover import score
from crossing import probe,KEYS
from paired import Table,signs
from time import process_time

N=192
REPEAT=64
CROSS=(CUT,131072,262144,524288,END)
DATES=(CUT,)+GRID


def predict():
    d=load(ROOT/'main_end.npz')
    v=d['w'][:N,[MAIN.index(a) for a in KEPT]]
    out=[]
    for i,ws in enumerate(v):
        x=np.random.default_rng([2328990,i]).normal(size=(8192,10))
        out.append([score(unpack(w),x) for w in ws])
    put(ROOT/'late_pred.npz',features=np.stack(out),arms=np.array(KEPT),steps=np.array([CUT]))


def acquire(n,repeat=False):
    if repeat:n=REPEAT
    data=load(ROOT/'main_end.npz')
    start=data['w'][:n,[MAIN.index(a) for a in KEPT]]
    rows=[]
    for g in range(0,n,GROUP):
        d=load(file('late',g))
        np.testing.assert_array_equal(d['steps'],GRID)
        rows.append(d)
    paths=np.concatenate([r['w'] for r in rows],axis=0)
    W=np.concatenate((start[:,:,None],paths),axis=2)
    if not repeat:
        put(ROOT/'late_end.npz',steps=np.array(DATES),arms=np.array(KEPT),w=W,
            draw=np.concatenate([r['x'] for r in rows]))
    obs,clamp=[],[]
    for i,steps in enumerate(W.transpose(0,2,1,3)):
        base=(2334000 if repeat else TEST)+i
        p=Panel([base,5],4096)
        q=Panel([base,5],16384)
        rng=np.random.default_rng([base,12])
        x=rng.normal(size=(4096,10))
        x=x[x[:,:9].max(1)>0]
        rotation=rng.integers(1,10)
        metrics=[]
        shifts=[]
        for t,w in zip(DATES,steps):
            z=active(w,q if t in (CUT,END) else p,KEPT)
            metrics.append(z)
            if t in CROSS:
                gates=z[:,ROLEKEYS.index('gate')]
                shifts.append([probe(unpack(v),x,int(e),rotation) for v,e in zip(w,gates)])
        obs.append(metrics)
        clamp.append(shifts)
        if (i+1)%32==0:print('long scores',i+1,'CPU',process_time())
    d=dict(metrics=np.stack(obs),probe=np.stack(clamp))
    assert all(np.isfinite(v).all() for v in d.values())
    put(ROOT/('late_repeat.npz' if repeat else 'late_obs.npz'),**d,steps=DATES,cross=CROSS,
        arms=np.array(KEPT),keys=np.array(ROLEKEYS+DECISION),probe_keys=np.array(KEYS))


if __name__=='__main__' and sys.argv[1] in ('forecast','score','repeat'):
    dict(forecast=predict,score=acquire,repeat=lambda:acquire(REPEAT,True))[sys.argv[1]](*map(int,sys.argv[2:]))
