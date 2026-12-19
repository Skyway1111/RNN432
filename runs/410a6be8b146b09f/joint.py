"""Post hoc count of strict candidate and full sign-cube decisions by solid angle."""
import numpy as np

from az import field,zoo
from az.native import INT,F64,kernel
from signs import PAIRS
from stats import Boot
from train import GRID


def exact(p,k,orient):
    p = np.ascontiguousarray(p,dtype=np.float64)
    assert p.shape[-1]==32
    y = np.zeros((*p.shape[:-1],2))
    kernel(__file__,'joint',(INT,INT,INT,F64,F64))(p.size//32,k,orient,p,y)
    assert (y>=-1e-13).all() and (y<=1+1e-13).all()
    assert np.all(y[...,0]+1e-13>=y[...,1])
    return y


def pilot():
    import panels
    # Compare to a held-out sign enumeration on unedited zoo networks.
    a = panels.panel(3,1648112,True,8192)
    p = np.stack([field.pack(zoo.checkpoint(i,2**30,(4,3))) for i in range(5)])
    q = exact(p,2,1)
    observed = np.array([panels.evaluate(row,'N',a)[0][[panels.PAIR,panels.STRICT]]
                         for row in p])
    err = abs(q-observed).max()
    assert err<.025
    assert exact(np.zeros((1,32)),3,1).sum()==0
    print('joint cube pilot n3 k2 maximum abs error 8192 sampling vs clipping',err)


def report(data,late):
    print('\nPost hoc joint Gaussian orbit clipping, zero threshold 1e−12. '
          'Mass finite precision, not a formal nonexistence proof.')
    pilot()
    for source,t,keys in [(data,1024,('PQ',)),(data,4096,('PQ',)),
                          (data,8192,PAIRS),(late,16384,('PQ',))]:
        b = Boot(len(source['P']))
        for pair in keys:
            k = PAIRS.index(pair)+1
            r = []
            for arm,direction in zip(pair,(1,-1)):
                p = source[arm][:,GRID.index(t)]
                values = exact(p,k,direction)
                r.append(values)
                ref = p.copy()
                ref[:,:4] *= -1
                np.testing.assert_allclose(exact(ref,k,direction*(-1)**k),values,
                                           rtol=0,atol=1e-12)
            out = np.stack(r)
            for j,name in enumerate(('pair8','strict8')):
                v = out[:,:,j]
                b.line(f'joint {pair} {name} {t}',v.mean(0))
                ids = np.argwhere(v>1e-12)
                print('nonzero arms',len(ids),'of',v.size,'max',v.max())
                if pair=='PQ' and len(ids):
                    for i,s in ids:
                        print('mass',pair[i],s,v[i,s])


def certificates(data,late):
    from az.model import integer_logits
    from signs import SIGNS
    print('Exact integer checks on the three positive-mass Q cases, positions zero-based.')
    for src,k,t,seed in [(data,28,4096,1650150),(data,22,8192,1650151),(late,15,16384,1650152)]:
        w = field.unpack(src['Q'][k,GRID.index(t)].astype(float),4,3)
        rng = np.random.default_rng(seed)
        for rep in range(128):
            z = np.abs(np.rint(100000*rng.normal(size=(16384,3)))).astype(np.int64)
            rows = np.arange(len(z))
            i,j,l = np.argsort(z,axis=1)[:,::-1].T
            ok = (z[rows,i]>z[rows,j])&(z[rows,j]>z[rows,l])&(z[rows,l]>0)
            for s in SIGNS:
                a = np.flatnonzero(ok)
                if not len(a):
                    break
                c = s.prod()<0
                y,alt = (j,l) if c else (l,j)
                u = z[a]*s
                h = np.zeros((len(u),4))
                for v in u.T:
                    h = np.maximum(h @ w.Wh.T+v[:,None]*w.Wi,0)
                out = h @ w.Wo.T
                row = np.arange(len(a))
                ok[a] = out[row,y[a]] > out[row,alt[a]]
                if t==16384:
                    ok[a] &= out[row,y[a]] > out[row,i[a]]
            if ok.any():
                break
        assert ok.any()
        base = z[np.flatnonzero(ok)[0]]
        x = base*SIGNS.astype(np.int64)
        a,b,c = np.argsort(base)[::-1]
        y = np.where(np.sign(x).prod(1)<0,b,c)
        other = b+c-y
        num,unit = integer_logits(w,x)
        r = np.arange(8)
        gap = num[r,y]-num[r,other]
        third = num[r,y]-num[:,a]
        assert min(gap)>0 and ((min(third)>0)==(t==16384))
        print('PCG64',seed,'round',rep,'Q start',1650000+k+(48 if t==16384 else 0),t,
              'base',base.tolist(),'answer',y.tolist(),'min pair and other-class margins',
              min(gap)/(unit*100000),min(third)/(unit*100000))
        print('exact min numerators',min(gap),min(third),'divisor',unit*100000)


def grid(data,late):
    print('Post hoc joint PQ full saved grid. t, arms, positive pair, strict, mean pair, strict')
    for src,base in [(data,1650000),(late,1650048)]:
        for j,t in enumerate(GRID[:src['P'].shape[1]]):
            if src is late and t<=8192:
                continue
            val = np.stack([exact(src[k][:,j],3,a) for k,a in [('P',1),('Q',-1)]])
            print(t,val.size//2,*np.sum(val>1e-12,(0,1)),*np.mean(val,(0,1)))
            for arm,i in np.argwhere(val[:,:,1]>1e-12):
                print('strict witness','PQ'[arm],base+i,t,val[arm,i,1])


if __name__=='__main__':
    from collect import load
    import torch
    torch.set_num_threads(1)
    data,late = load('main'),load('late')
    report(data,late)
    certificates(data,late)
    grid(data,late)
