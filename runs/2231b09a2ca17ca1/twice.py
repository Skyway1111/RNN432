"""Two-input paired sampling. Gaussian risk from exact hidden and decision angles."""
import sys
from time import process_time
from functools import cache
from spec import *
from az import tiny,overlap,centers
from az.native import F64,I32,INT,kernel

AGE = 8192
TAPS = (64,256,1024,2048,4096)
RULES = ('N','D','A','AN','NA','P','Q','PN','QN','NP','NQ','N-','N+','A-','A+','AN-','AN+')


@cache
def step():
    return kernel(__file__,'pairs',(INT,INT,INT,F64,F64,I32,F64),*overlap.FLAGS)


def recipe(arm):
    k = arm.strip('+-')
    scale = 1 if arm.endswith('-') else 3 if arm.endswith('+') else 2
    return k[0],k[-1],scale


def settings(arms):
    mode = dict(N=(1,1),D=(2,2),A=(0,0),P=(0,2),Q=(2,0))
    return np.array([[*mode[m],*mode[v],1024,0,r/2] for m,v,r in map(recipe,arms)],float)


def fork(state,seed,horizon=4096,rules=RULES):
    cases = np.repeat(state[None],len(rules),axis=0)
    policy = np.array([['NDAPQ'.index(m),'NDAPQ'.index(v),r] for m,v,r in map(recipe,rules)],np.int32)
    rng = np.random.default_rng(seed)
    path = np.empty((horizon,len(cases),10))
    snaps = []
    t = 0
    for tap in TAPS:
        if horizon<tap: break
        while t<tap:
            k = min(256,tap-t)
            step()(AGE+t,k,len(cases),rng.normal(size=(k,2,1024)),cases,policy,path[t:t+k])
            t+=k
        snaps.append(cases.copy())
    assert t==horizon and np.isfinite(path).all()
    return path,np.stack(snaps,1)


def sign_error(w):
    good = overlap.oriented(w)
    v = overlap.solve(w[good])
    # Charge orientation losses with exact sectors computed on each sign.
    err = np.empty((len(w),2))
    atan = lambda x: np.arctan(x)/(2*np.pi)
    s = np.array([1,-1])
    left = np.where(v['overlap'],v['cut'],v['hi'])
    right = np.where(v['overlap'],v['cut'],v['lo'])
    err[good] = (atan(left)-atan(s)).clip(min=0)+(atan(s)-atan(right)).clip(min=0)
    err[good] += atan(np.clip(s,left,right))-atan(left)
    for k,z in enumerate(s):
        if np.all(good): break
        a,b,d,u = overlap.planes(w[~good],z)
        bounds = np.tile([-np.pi/2,np.arctan(z),np.pi/2],(len(a),1))
        t = np.sort(np.c_[bounds,u],axis=1)
        y = np.tan(.5*(t[:,1:]+t[:,:-1]))
        q = ((a[:,None]*y[:,:,None]+b[:,None]).clip(0)*d[:,None]).sum(-1)
        err[~good,k] = (np.diff(t)*((q>0)!=(y<z))).sum(1)/(2*np.pi)
    return err


def measures(path):
    t,a,_ = path.shape
    flat = path.reshape(-1,10)
    e = sign_error(flat).reshape(t,a,2)
    g = overlap.oriented(flat)
    v = overlap.solve(flat[g])
    c = np.zeros((len(flat),2))
    c[g] = v['cut']-[1,-1]
    c = c.reshape(t,a,2)
    windows = [slice(max(0,q//2),q) for q in TAPS if q<=t]
    return dict(error=np.stack([e[r].mean(0) for r in windows],1),
                center2=np.stack([(c[r]**2).mean(0) for r in windows],1),
                losses=(~g).reshape(t,a).sum(0),disjoint=(~v['overlap']).sum())


def dev(n):
    out=[]
    for i in range(n):
        s = DEV+800+i
        state = next(overlap.checkpoints(s,[AGE]))
        if not overlap.eligible(state[0]): continue
        path,z = fork(state,[s,1])
        m = measures(path)
        raw = path[-1]
        b = overlap.solve(raw)
        width = overlap.widths(raw,32)
        if not out:
            print('illustration',s,'S',b['margin'].sum(1),'state',state[0])
            np.testing.assert_allclose(sign_error(path[:,0]).sum(1),overlap.mass(path[:,0],path[:,0])[:,2],atol=1e-14)
            ordinary = next(overlap.checkpoints(s,[AGE]))
            rng = np.random.default_rng([s,1])
            for t in range(0,len(path),256):
                overlap.advance(AGE+t,ordinary[None],[0],rng.normal(size=(256,2,1024)),np.zeros(256,np.int32))
            np.testing.assert_allclose(ordinary,z[0,-1],atol=1.e-10)
            print('ordinary +4096 exact-angle and Adam audit',abs(ordinary-z[0,-1]).max())
        out.append(np.column_stack([m['error'][:,-1],width,b['margin'].sum(1),
                                    m['losses'],z[:,-1,2,2:6].mean(1)]))
    print('dev starts, eligible, seconds',n,len(out),process_time())
    for name,row in zip(RULES,np.mean(out,axis=0)):
        print(name,row)


if __name__=='__main__':
    dev(int(sys.argv[1]))
