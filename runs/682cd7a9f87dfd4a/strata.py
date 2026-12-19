"""Exact stratum weights, common magnitudes/permutations, coupled decisions."""
import sys
from time import monotonic

from score import predict
from spec import *

MASS = np.array([1,1,8,1,1,8,7,7,56])/90
CATS = 'AH AM AL BH BM BL DH DM DL'.split()
CELLS = 'N A B C D T U V CEh CEs C+dA C+A AB Pair8 sign other'.split()
PAIRS = [('N','U'),('V','A'),('N','A'),('B','A'),('N','C'),('N','T'),('C+dA','C'),
         ('C+A','C'),('N','CEh'),('CEs','CEh'),('Pair8','AB'),('D','C'),('sign','U'),('other','U')]
SCORES = 'gain loss switch wrongSwap choose10 choose9'.split()


def panel(seed,n):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.normal(size=(n,10)),axis=1)[:,::-1]
    ix = np.arange(n)
    first = rng.random((n,8)).argsort(1)
    high = np.zeros(n,int)
    middle = high+1
    low = rng.integers(2,10,n)
    tail = rng.integers(2,9,n)
    values = []
    for pos in [high,middle,tail]:
        for other in [high,middle,low]:
            # Insert input 10 at its rank among the other 9; then insert input 9.
            order = np.column_stack((first+(first>=pos[:,None]),pos))
            order += order>=other[:,None]
            rank = np.column_stack((order[:,:8],other,order[:,8]))
            np.testing.assert_array_equal(rank.argsort(1).argsort(1),rank)
            a = x[ix[:,None],rank]
            np.testing.assert_array_equal((a>a[:,8,None]).sum(1),other)
            np.testing.assert_array_equal((a[:,:8]>a[:,9,None]).sum(1),pos)
            values.append(a)
    z = np.concatenate(values)
    return z,z.argsort(1)[:,-2]


def classify(w,x):
    a,r,o = unpack(w)
    return predict(cond(w,x)@o.T)


def score(weights,inputs):
    x,y = inputs
    N = len(y)//len(MASS)
    pred = {name:classify(weights[ARMS.index(name)],x) for name in CELLS}
    def hit(v):
        return v.reshape(len(MASS),N).mean(1)
    acc = np.array([hit(pred[name]==y) for name in CELLS])
    data = []
    for a,b in PAIRS:
        first,second = pred[a],pred[b]
        x1,x2 = first==y,second==y
        gain,loss = hit(x1&~x2),hit(~x1&x2)
        change = hit(first!=second)
        data.append([gain,loss,change,change-gain-loss,hit(first==9)-hit(second==9),hit(first==8)-hit(second==8)])
        np.testing.assert_allclose(gain-loss,acc[CELLS.index(a)]-acc[CELLS.index(b)],rtol=0,atol=1e-15)
    return acc,np.array(data)


def compute(w,seed,n):
    x = panel(seed,n)
    return [np.array(v) for v in zip(*(score(row,x) for row in w))]


def main(arg):
    now = monotonic()
    if arg=='smoke':
        w = np.load(CACHE/'dev0000.npz')['w'][:2,:,-1]
        vals = compute(w,DEV+301,2048)
        print('strata development check',digest(*vals),[v.shape for v in vals])
    else:
        start,count = map(int,arg.split(','))
        w = np.load(HERE/'active.npz')['w'][start:start+count]
        vals = [np.array(v) for v in zip(*(compute(w,TEST+s,2048) for s in (40,41)))]
        print('coupled ranks',start,count,digest(*vals))
        np.savez(CACHE/f'strata{start}.npz',acc=vals[0],changes=vals[1])
    print('seconds',monotonic()-now)


def pack(n):
    vals = [dict(np.load(CACHE/f'strata{i}.npz')) for i in range(0,512,n)]
    out = {k:np.concatenate([z[k] for z in vals],axis=1) for k in vals[0]}
    assert out['acc'].shape==(2,512,len(CELLS),9)
    np.savez_compressed(HERE/'strata.npz',**out)
    print('coupled decisions',digest(*out.values()))


if __name__=='__main__':
    pack(int(sys.argv[2])) if sys.argv[1]=='pack' else main(sys.argv[1])
