"""CPU training and weight diagnostics for a signed record threshold."""
from ctypes import CDLL, c_int, c_void_p
from pathlib import Path
from threading import Lock
import numpy as np

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng
AGE = 8192
B = 1024
P = 432
ARMS = 'NUHRLGAIPK'
_f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
_step = CDLL(str(HERE/'.cache/trainer.so')).train
_step.argtypes = [_f32, c_int, c_int, _f32, c_int, c_int, c_void_p, c_void_p, c_void_p]
_step.restype = None
lock = Lock()


def initial(seed):
    from az.zoo import initialize, flat
    with lock:
        return np.stack([flat(initialize(seed)), np.zeros(P), np.zeros(P)]).astype('f')


def parts(w):
    return w[:16], w[16:272].reshape(16,16), w[272:].reshape(10,16)


def batches(rng,n):
    return rng.standard_normal((n,10,B), dtype=np.float32)


def advance(s,t,x,arm='N',j=0,target=None,log=False,gradient=None):
    traced=log or arm!='N'
    assert s.shape==(3,P) and x.shape[1:]==(10,B) and 0<=j<16
    if gradient is not None:
        assert gradient.flags.c_contiguous and gradient.dtype==np.float32 and gradient.shape==(P,)
    if arm not in 'NUPK':
        assert target.shape==(len(x),6) and target.dtype==float and target.flags.c_contiguous
    detail=np.empty((len(x),6)) if traced else None
    _step(s,t,len(x),x,ARMS.index(arm),j,
          *[v.ctypes.data if v is not None else None for v in (target,detail,gradient)])
    return detail


def prefix(seed,data,age):
    s=initial(seed)
    rng=RNG(data)
    for t in range(0,age,256):
        advance(s,t,batches(rng,min(256,age-t)))
    return s


def choose(w,x):
    a,r,_=parts(w.astype(float))
    m=np.zeros(len(x))
    z=np.zeros((len(x),16))
    err=np.zeros(16)
    for v in x.T:
        p=z@r.T
        err+=np.square(p+m[:,None]*a).sum(0)
        z=(p+v[:,None]*a).clip(0)
        m=np.maximum(m,v)
    return int(np.divide(err,a*a,out=np.full(16,np.inf),where=a!=0).argmin())


def rows(j):
    return np.arange(16)+(j+1)*16


def transplant(keep, donor, which, j):
    s=keep.copy()
    mask=np.zeros_like(s,dtype=bool)
    match which:
        case 'mom': mask[1:]=True
        case 'v': mask[2]=True
        case 'm': mask[1]=True
        case 'vR': mask[2,16:272]=True
        case 'vNotR': mask[2,:16]=mask[2,272:]=True
        case 'vRow': mask[2,rows(j)]=True
        case 'vCol': mask[2,16+j:272:16]=True
        case 'vA': mask[2,:16]=True
        case 'vO': mask[2,272:]=True
        case 'vRest':
            mask[2,16:272]=True
            mask[2,rows(j)]=False
            mask[2,16+j:272:16]=False
        case 'vGlobal'|'vLayer':
            x=parts(s[2]) if which=='vLayer' else (s[2],)
            y=parts(donor[2]) if which=='vLayer' else (donor[2],)
            for p,q in zip(x,y):
                p*=q.sum()/p.sum()
        case 'context':
            mask[0,16:272]=True
            mask[0,rows(j)]=False
            mask[0,16+j:272:16]=False
        case 'row': mask[0,rows(j)]=True
        case 'a': mask[0,j]=True
        case 'out': mask[0,272:]=True
        case 'else':
            mask[0,272:]=True
            mask[0,272+j::16]=False
        case 'col': mask[0,16+j:272:16]=True
        case 'block':
            mask[0,rows(j)]=True
            mask[0,16+j:272:16]=True
            mask[0,272+j::16]=True
            mask[0,j]=True
        case 'inputs': mask[0,:16]=True
        case 'R': mask[0,16:272]=True
        case 'norm'|'gain'|'scale'|'tilt':
            a,r,o=parts(s[0])
            b,q,p=parts(donor[0])
            others=np.arange(16)!=j
            if which in ('norm','gain'):
                selected=others if which=='norm' else np.ones(16,bool)
                def strength(o):
                    return np.linalg.norm((o-o.mean(0))[:,selected])
                o[:,selected]*=strength(p)/strength(o)
            else:
                f=np.ones(16)
                f[j]=np.clip(abs(b[j]/a[j]),.25,4.)
                if which=='tilt':
                    f[others]=np.clip(np.linalg.norm(b[others])/np.linalg.norm(a[others]),.25,4.)
                ratio=np.r_[f,(f[:,None]/f).ravel(),np.tile(1/f,10)]
                s[0]*=ratio
                s[1]/=ratio
                s[2]/=ratio**2
        case _: raise ValueError(which)
    s[mask]=donor[mask]
    return s


def actions(z,j,swaps):
    return {f'{from_}{what}':transplant(z[from_],z['U' if from_=='N' else 'N'],what,j)
            for what in swaps for from_ in ('U','N')}


def evaluate_simple(w,x):
    a,r,o=parts(w.astype(float))
    h=np.zeros((len(x),16))
    for v in x.T:
        h=(h@r.T+v[:,None]*a).clip(0)
    return ((h@o.T).argmax(1)==x.argsort(1,kind='stable')[:,-2]).mean()
