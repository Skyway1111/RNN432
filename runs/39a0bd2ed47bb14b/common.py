from pathlib import Path
from hashlib import sha256
from io import BytesIO
from subprocess import check_output
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / '.cache'
F = 1700000
PILOT = 1719000
T = np.arange(131072)
RATES = (.01*np.minimum(T/16384, 1)*np.maximum(.01**(2*T/2**20),.01)).astype('f')


def digest(*arrays):
    d = sha256()
    for a in arrays:
        d.update(np.ascontiguousarray(a))
    return d.hexdigest()


def archive(key):
    ref = dict(teacher='6b57daa18114c821a62b16ea5f80670f62a559ee:runs/d4079411d246c87c/weights',
               memory='1e6e77ab4895d11c4b33cba4f4c65a71d0dbb44d:runs/129e45d74d2b79bb/data',
               cpu='0131793f6a55ed0bd7026d4f8736fc7164c6218f:runs/ab89260d23abe049/fresh')[key]
    data = check_output(['git','show',ref+'.npz'])
    if key=='teacher':
        assert sha256(data).hexdigest()=='1bbd99bd38a4f52b49f9b2931acb7f65ab57329ba7e01f232e32f1a331d37510'
    return np.load(BytesIO(data))


def zoo(seed,t):
    with np.load('data/checkpoints.npz') as z:
        return np.concatenate([z[k].ravel() for k in z if k.startswith(f's{seed}.{t*1024}.')])


def unpack(w):
    w = np.asarray(w,dtype=float)
    assert w.shape==(432,) and np.isfinite(w).all()
    return w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16)


def arr_index(a,j):
    return np.take_along_axis(a,j[...,None],axis=-1)[...,0]


def run(w,x,full=False):
    a,r,o = unpack(w)
    h = np.zeros((*x.shape[:-1],16))
    states = []
    for z in np.moveaxis(x,-1,0):
        h = (h@r.T+z[...,None]*a).clip(min=0)
        if full:
            states.append(h)
    return np.stack(states,axis=-2) if full else h


class Sites(NamedTuple):
    j: int
    i: np.ndarray
    gain: float


def select(w,source=None,rows=None):
    a,r,o = unpack(w)
    sd = o[:8].std(0)
    scale = abs(a)*sd
    i = np.argsort(-scale)[:3] if rows is None else np.asarray(rows)
    v = sd[i,None]*(-r[i]*a.clip(min=0)).clip(min=0)
    g = np.sqrt((v*v).sum(0))/max(np.linalg.norm(scale[i]),1e-30)
    j = int(np.where(a>0,g,-np.inf).argmax()) if source is None else int(source)
    return Sites(j,i,g[j])


def polarity(w):
    a,r,o = unpack(w)
    q = (a*o[:8].std(0))**2
    return np.sign(a)@q/q.sum()


def old(rows):
    return np.array([select(w).gain for w in rows])


def previous(details=False):
    with archive('teacher') as z:
        w1 = z['pre'][:,0]
        w2 = z['post'][:,0,-1:]
        source = np.concatenate((w1,w2),1)
    if details:
        with np.load('data/checkpoints.npz') as z:
            print('zoo',z.files[:9])
        for key in ('cpu','teacher','memory'):
            with archive(key) as z:
                print(key,[(k,z[k].shape) for k in z.files])
                if key=='memory': print('saved',z['saved'].tolist()[:12],z['saved'].tolist()[-12:],z['sources'])
    return source


if __name__=='__main__':
    source = previous(True)
    z = np.stack([zoo(2,t) for t in (4096,8192,16384,32768,65536,131072,262144,524288,1048576)])
    print('S2',z[0,:16].round(2))
    print('S2 at 2^12..20',old(z))
    print('S2 final',select(z[-1]))
    assert abs(select(z[-1]).gain-104.042817)<1e-5
    print('813000..63, units of 4096 through 65536, then 131072. All A')
    for i,ws in enumerate(source):
        print(i,*('%.3g'%v for v in old(ws)))
    arr = np.array([old(rows) for rows in source])
    print('counts, time, >.5 >1 >2 >3 >5 >10')
    for t,row in enumerate(arr.T):
        print(t+1,*((row>x).sum() for x in (.5,1,2,3,5,10)))
    print('strong trajectories at t=65536 or 131072')
    for idx in np.where((arr[:,15:]>10).any(1))[0]:
        print(idx,*(f'{select(w).j}/{",".join(map(str,select(w).i))}/{select(w).gain:.2f}' for w in source[idx,[1,2,3,5,7,15,16]]))
