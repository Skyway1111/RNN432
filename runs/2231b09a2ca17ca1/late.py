"""Retain optimizer and clock, replace every training source with iid Gaussian batches."""
from cohort import *
from time import monotonic

CUT=65536
GRID=(CUT+64,CUT+1024,81920,98304,131072,196608,262144,393216,524288,786432,END)
KEPT=('N','D','C','D/C')


def start(source,arms=KEPT):
    d=load(source)
    return d['state'][:,[list(d['arms']).index(k) for k in arms]]


def chain(n,k):
    from train import Chain
    return Chain(n,('N',)*k,raw=2)


def pilot():
    from train import resources
    q=start(CACHE/'dev32_65536.npz')
    d=np.tile(q,(2,1,1,1))
    tr=chain(GROUP,len(KEPT))
    results=[]
    for variant in (d,d[:,::-1].copy()):
        tr.start(variant,CUT,DEV+1920)
        t=monotonic()
        out=tr.frames([CUT+64,CUT+1024,CUT+8192])
        dt=monotonic()-t
        print('late forecast seconds per 64 x',len(KEPT),round(dt*(END-CUT)/8192,3))
        results.append(out)
    a,b=results
    for k in ['state','w']:
        np.testing.assert_array_equal(a[k],b[k][:,::-1])
    np.testing.assert_array_equal(a['x'],b['x'])
    print('reversed pilot bitwise',digest(a['w'],a['state']))
    resources()


def train(g):
    from train import resources
    d=start(file('main',g))
    tr=chain(GROUP,len(KEPT))
    tr.start(d,CUT,TRAIN+2000+g)
    t=monotonic()
    w,x=[],[]
    for age in GRID:
        out=tr.frames([age])
        w.append(out['w'])
        x.append(out['x'])
        print('late',g,'through',age,'seconds',round(monotonic()-t,3),'finite',np.isfinite(w[-1]).all())
    put(file('late',g),w=np.concatenate(w,2),x=np.concatenate(x,1),
        state=out['state'],steps=np.array(GRID),arms=np.array(KEPT))
    resources()


if __name__=='__main__':
    mode=sys.argv[1]
    dict(pilot=pilot,train=train)[mode](*map(int,sys.argv[2:]))
