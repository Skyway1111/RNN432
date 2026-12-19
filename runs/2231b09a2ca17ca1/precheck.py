"""Compare blind procedures on development trajectories. Never reads held outcomes."""
from spec import *
from target import targets,DATES
from birth import STEPS,METHODS
import sys


def metrics(q,r):
    s = np.sign(q*r)
    return np.array([(s.mean()+1)/2, np.vdot(q,r)/(np.linalg.norm(q)*np.linalg.norm(r)+1e-16),
                     np.sum((q-r)**2)/np.sum(r**2)])


def delta(x,arms,names):
    a,b = (list(arms).index(k) for k in names)
    return x[:,a].astype(float)-x[:,b]


def assay(x,seed,n):
    rows = []
    for i,arms in enumerate(x):
        panel = np.random.default_rng(seed+i).normal(size=(n,10))
        rows.append([targets(unpack(w),panel) for w in arms])
    return np.stack(rows)


def report(packs,block,n):
    src = load(CACHE/'dev32_65536.npz')
    col = load(CACHE/'color48.npz')
    f = load(CACHE/f'pred{packs}_{block}.npz')
    for t in (512,1024):
        j = STEPS.index(t)
        q = f['w'][:,:,j]
        y = src['w'][:,:,[128,512,1024].index(t)]
        ck = col['w'][:,:,DATES.index(t)]
        print(t,'sign cos relmse W R O')
        for arms,z,ij,pair in [(src['arms'],y,'CD','CD'),(src['arms'],y,'AB','AB'),
                               (col['arms'],ck,'PQ','PQ'),(col['arms'],ck,('DP','DQ'),'PQ')]:
            actual = delta(z,arms,ij)
            a,b=pair
            estimates=[(a,b),('s'+a,'s'+b if 's'+b in METHODS else b)]
            if a!='A': estimates.append(('l'+a,'l'+b if a=='P' else b))
            if a=='P': estimates.append(('rP','rQ'))
            for x in estimates:
                vec = delta(q,METHODS,x)[:len(z)]
                print(ij,x,np.round(np.concatenate([metrics(vec[:,k],actual[:,k]) for k in (slice(None),slice(16,272),slice(272,None))]),3))
        if not n: continue
        m=colors(f['mask'])
        print('test exceptions after slot sign, corr fore, uniform class base sign, fore sign, desired neg frac, fore neg frac, precision')
        k = ['P','Q','lP','lQ','sP','sQ']
        g = assay(q[:,[METHODS.index(x) for x in k]],DEV+1150,n)
        v = assay(ck[:,[list(col['arms']).index(x) for x in ['P','Q','DP','DQ']]],DEV+600,n)
        for p,label in [(0,'choice'),(1,'acc'),(5,'score Y'),(9,'z std'),(10,'norm'),(11,'angular')]:
            for a,b in [(0,1),(2,3)]:
                obs=(v[:,a,p]-v[:,b,p])*m
                vals=[]
                for i in (0,2,4):
                    est=(g[:,i,p]-g[:,i+1,p])*m
                    vals.append([np.corrcoef(est.ravel(),obs.ravel())[0,1],.5+.5*np.sign(est*obs).mean(),
                              (est<0).mean(),(obs[est<0]<0).mean() if (est<0).any() else 0])
                print(label,a,'+.−',round(.5+.5*np.sign(obs).mean(),3),round((obs<0).mean(),3),np.round(np.ravel(vals),3))


if __name__=='__main__': report(*map(int,sys.argv[1:]))
