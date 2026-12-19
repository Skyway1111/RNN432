"""Equidistant low/high-frequency lessons for one position and ten outputs."""
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE/'.cache'
CUT = 1024
END = 65536
GRID = (1088, 1280, 2048, 4096, 8192, 16384, 32768, 65536)
W = .30
I = np.eye(10)
DEV, HELD = 1899000, 1880000


BLOCK = 8
EARLY = GRID[:5]
LATE = GRID[5:]
FAMILIES = dict(N=1,E=4,W=4,P=4,R=4,G=4,O=2,I=2)

def keyset(arms):
    return [f'{a}{i}' for a in arms for i in range(FAMILIES[a])]



def filename(dev,at,name):
    return WORK/f'{"dev" if dev else "held"}-{at:04}-{name}.npz'


def arrays(dev,at,name):
    with np.load(filename(dev,at,name)) as z:
        return dict(z)



@cache
def table():
    def orbit(s):
        v = np.array([1 if x=='+' else -1 for x in s])
        return np.unique([np.roll(z*v,k) for z in (1,-1) for k in range(10)],axis=0)
    a,b = orbit('+++-----++'), orbit('+-+--+-++-')
    out = np.full((252,10),-1)
    for k,c in enumerate(combinations(range(10),5)):
        out[k,list(c)] = 1
    records = []
    for x,y in combinations(a,2):
        if x@y!=2:
            continue
        eligible = b[(b@x==2)&(b@y==2)]
        for v,w in combinations(eligible,2):
            if v@w==2:
                rows = np.stack((x,y,v,w))
                for c in out[(out@rows.T==2).all(1)]:
                    records.append(np.vstack((rows,c)))
    return np.stack(records)


def codes(seed):
    rng = np.random.default_rng(seed)
    a = table()[rng.integers(140)]
    k,l = rng.integers(2,size=2)
    z = a[[k,1-k,2+l,3-l,4]]
    return np.stack([z,z[:,rng.permutation(10)]])


def targets(code,w):
    # (...,5,10) -> (...,4,10,10)
    b,c = code[...,:4,:], code[...,4:,:]
    return (1-w)*I + (w/10)*(1+b[...,None]*c[...,None,:])


def labels(c):
    n = len(c)
    return np.concatenate([np.tile(I,(n,1,1,1)),targets(c[:,0],1),targets(c[:,0],W),
                           targets(c[:,1],1)],axis=1).astype('f')


def seeds(dev,start):
    return (DEV+200 if dev else 1883000) + start


def stream(dev,start,branch):
    return (DEV+400 if dev else 1886000) + start*3 + branch


def check():
    z = table()
    assert z.shape==(140,5,10)
    assert (z.sum(-1)==0).all()
    assert (z@z.transpose(0,2,1)==8*np.eye(5)+2).all()
    psd = abs(np.fft.rfft(z[:,:4],axis=-1)[...,1:])**2
    psd[...,-1] /= 2
    assert (psd.argmax(-1)==[0,0,3,3]).all()
    stats = []
    for w in (1.,W):
        t = targets(z,w)
        assert (t>=0).all() and np.allclose(t.sum(-1),1) and np.allclose(t.sum(-2),1)
        dist = ((t[:,:,None]-t[:,None])**2).sum((-2,-1))
        assert np.allclose(dist,1.6*w**2*(1-np.eye(4)))
        for v in (np.linalg.svd(t,compute_uv=False),np.sort(t.reshape(len(t),4,-1),-1)):
            assert np.allclose(v,v[0,0])
        if w==1:
            q = t.transpose(0,1,3,2)@t
            assert np.allclose(q,q[:,:1])
        entropy = -(t*np.log(t.clip(1e-40))).sum(-1).mean(-1)
        assert np.allclose(entropy,entropy[0,0])
        stats.append((w,np.sqrt(dist[0,0,1]),entropy[0,0],np.linalg.norm(t[0,0]-.1)))
    print('Checked 140 quartets, all pairs and shifts. w, distance, mean entropy, centered norm',np.array(stats))
    print('temporal-code powers',psd[0]/100*2)
    assert labels(np.stack([codes(DEV+300+i) for i in range(8)])).shape==(8,13,10,10)


if __name__=='__main__':
    check()
