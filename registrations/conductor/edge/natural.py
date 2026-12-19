"""Does the normal response approach the instability in ordinary, unmodified training?"""
import numpy as np,sys
from time import process_time
from turn import AGE,T,ROOT,design,follow,modes
from az import response,overlap as o,centers as c
from forecast import spectrum

def path(seed,age=AGE,final=2**20):
    ini=next(o.checkpoints(seed,[age]))
    if not o.eligible(ini[0]):return None
    rng=np.random.default_rng([seed,0])
    for i in range(age//512):
        rng.standard_normal((512,2,1024))
    cfg=design()[-1:]
    age_stamp=np.unique(np.r_[age,2**np.arange(14,21),np.arange(3,17)*8192, 196608,393216,655360,786432])
    age_stamp=age_stamp[age_stamp<=final]
    state=ini[None].copy()
    rows=[]
    for t in range(age,final,512):
        w=np.empty((513,1,3,10));w[0]=state
        f=cfg
        from turn import kernel,INT,F64,I32
        import turn
        run=kernel(turn.__file__,'turn',(INT,INT,INT,F64,F64,F64,F64,F64,F64,I32),*o.FLAGS)
        rule=np.empty(64);fix=np.ones(10);bad=np.zeros(1,np.int32)
        batch=rng.standard_normal((512,2,1024))
        run(t,512,1,batch,state,f,rule,fix,w[1:],bad)
        if t+512 in age_stamp or t==age:
            d,R,u,h,S,l,D=modes(w,cfg,t)
            dc=np.diff(u[:,0],axis=0)
            sq=np.sum(dc**2,axis=1)
            signs=(dc[1:]*dc[:-1]).sum(1)<0
            m=np.linalg.norm(w[-1,0,0])
            z=np.r_[t+512,d.mean((0,1)),d[:,:,1].max(),S[-1,0],l[-1,0],m,np.mean(u**2)**.5,sq.mean()**.5,signs.mean(),np.mean(abs(u))/np.pi/2]
            rows.append(z)
    return np.array(rows)
if __name__=='__main__':
    tt=process_time();X=[]
    starts=[int(p.stem.split('-')[-1]) for p in sorted(ROOT.glob('dev-*.npz'))]
    N,F=map(int,sys.argv[1:3])
    for seed in starts[:N]:
        q=path(seed,final=F)
        X.append(q)
        print('done',seed,'CPU',round(process_time()-tt,2),flush=True)
    x=np.stack(X)
    np.savez(ROOT/('natural%d.npz'%N),values=x,seeds=starts[:N])
    np.set_printoptions(precision=6,linewidth=165,suppress=True)
    print('end step, d1,d2,max, S, strengths, ||W||, rms thresh, rms change, sign alt, error')
    print(np.mean(x,axis=0))
