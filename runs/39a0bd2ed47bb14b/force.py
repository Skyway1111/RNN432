"""Natural development gradients broken down by lag and previous record."""
import sys
from scipy.special import softmax
from common import *


def design(n,seed):
    x = np.random.default_rng(seed).normal(size=(n,10))
    inc = np.diff(np.maximum.accumulate(np.pad(x,((0,0),(1,0))),1),axis=1)
    return x,inc[:,:9]


def fields(w,x):
    a,r,o = unpack(w)
    h = run(w,x,True)
    target = x.argsort(1)[:,-2]
    out = h[:,-1]@o.T
    error = softmax(out,1)
    correct = out.argmax(1)==target
    error[np.arange(len(x)),target] -= 1
    pr = error@o
    prev = []
    for t in reversed(range(1,10)):
        u = pr*(h[:,t]>0)
        prev.append(u)
        pr = u@r
    return h[:,:9],np.stack(prev[::-1],axis=1),correct.mean()


def explain(w,j,i,x,inc):
    a,r,o = unpack(w)
    h,u,acc = fields(w,x)
    norm = np.linalg.norm
    H = h[:,:,j]
    rate = (H*inc).sum()/max(1e-10,norm(H)*norm(inc))
    rec = inc>0
    print(f'j={j} a={a[j]:.2f} inc cos={rate:.4f} energy(R)={norm(H*rec)**2/max(1e-9,norm(H)**2):.3f} accuracy={acc:.3f}')
    for k in i:
        g = u[:,:,k]*H
        mean = g.mean(0)
        R = (g*rec).mean(0)
        sig = g.sum(1).std()/32
        std = max(sig,1e-13)
        grad = g.sum(1)
        dirty = (g!=0)
        print(f'i={k:02} r={r[k,j]:+6.2f} a={a[k]:+5.2f} sd={o[:8,k].std():.2g} on={dirty.mean():.4f} mu={grad.mean():+.2g} sd(B)={sig:.2g} z={mean.sum()/std:+.2f} REC={R.sum()/std:+.2f} step',*(f'{v/std:+.2f}' for v in mean))
        print('  RecProb|Both',*(f'{v:.3f}' for v in (dirty*rec).sum(0)/dirty.sum(0).clip(min=1)),'recSD',f'{(g*rec).sum(1).std()/32/std:.2f}')


if __name__=='__main__':
    X,C = design(int(sys.argv[1]),PILOT+11)
    source = previous()
    for k in [-1,0,4,13,18,33,34,37,51,59,61,62,1,7,9,12,15,30]:
        ws = source[k] if k>=0 else np.stack([zoo(2,2**n) for n in range(12,21)])
        j,i,_ = select(ws[-2] if k!=51 else ws[5])
        for t in ([1,2,3,5,8] if k<0 else [1,2,3,5,7] if k in (4,13,18,33,51,59,61) else [2,3]):
            print('model',k,'time',2**(12+t) if k<0 else (t+1)*4096)
            explain(ws[t],j,i,X,C)
