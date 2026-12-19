"""All permutations of the expected Gaussian order statistics, two fixed symbols at a time."""
import itertools
import resource
import sys
import time
from math import factorial
import numpy as np

from spec import CACHE, FIRST, HERE, TIMES


def tree():
    from scipy.special import betainc,ndtr
    from scipy.integrate import quad
    def mean(k):
        def integrand(t):
            return betainc(k,11-k,ndtr(-t))-betainc(11-k,k,ndtr(-t))
        return quad(integrand,0,12,epsabs=1e-14)[0]
    template = np.array([mean(i) for i in range(1,11)])
    n = factorial(8)
    base = np.fromiter(itertools.chain.from_iterable(itertools.permutations(range(8))),
                       np.uint8,n*8).reshape(n,8)
    groups = []
    for a,b in itertools.permutations(range(10),2):
        remaining = np.delete(np.arange(10,dtype=np.uint8),[a,b])
        ranks = remaining[base]
        y = np.full(n,0 if a==1 else 1) if 1 in (a,b) else (ranks==1).argmax(1)+2
        steps = [ranks[::factorial(7-t),t] for t in range(8)]
        groups.append((a,b,y.astype(np.uint8),steps))
    return template,groups


def count(row,design):
    template,groups = design
    wi,wh,wo = row[:16],row[16:272].reshape(16,16),row[272:].reshape(10,16)
    inject = template[:,None]*wi
    first = np.maximum(inject,0)@wh.T
    n,minimum,ties = 0,np.inf,0
    ids = np.arange(factorial(8))
    for a,b,y,steps in groups:
        h = np.maximum(first[a]+inject[b],0)[None]
        for j,inputs in enumerate(steps):
            h = ((h@wh.T)[:,None,:]+inject[inputs].reshape(-1,8-j,16)).reshape(-1,16)
            np.maximum(h,0,out=h)
        z = h@wo.T
        winner = z.argmax(1)
        n += np.count_nonzero(winner==y)
        top = z[ids,winner]
        z[ids,winner] = -np.inf
        gap = top-z.max(1)
        minimum = min(minimum,gap.min())
        ties += np.count_nonzero(gap==0)
    return n,minimum,ties


def run(first,n):
    start = time.monotonic()
    design = tree()
    with np.load('data/models.npz') as raw:
        example = np.concatenate([raw['example.'+p].ravel() for p in ['Wi','Wh','Wo']])
    reference = count(example,design)
    print('Archive example all permutations hits, min gap, ties',reference,'seconds',time.monotonic()-start)
    assert reference[0]==3627397 and reference[2]==0
    for seed in range(first,first+n):
        with np.load(CACHE/f'train{seed}.npz') as src:
            row = np.array([count(src[a][TIMES.searchsorted(4096)].astype(float),design) for a in 'NK'])
        np.save(CACHE/f'order{seed}.npy',row)
        if (seed-first+1)%4==0:
            print('All permutations through',seed,'wall',time.monotonic()-start,'CPU',time.process_time())
    print(f'Order check wall={time.monotonic()-start:.2f}s CPU={time.process_time():.2f}s RSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f}MiB')


def report():
    from report import Pairs,Panel
    s = np.load(HERE/'scores.npz')
    x = np.load(HERE/'orders.npy')
    p = Panel(s,s['scores'][0])
    n,k = x[:,:,0].T/factorial(10)
    show = Pairs(len(x)).show
    print('All 10! orders, FP64, minimum gap',x[:,:,1].min(),'ties',x[:,:,2].sum())
    print('start hitsN hitsK minGapN minGapK tiesN tiesK')
    for i,seed in enumerate(s['seeds']):
        print(seed,*x[i,:,0].astype(int),*x[i,:,1],*x[i,:,2].astype(int))
    show('Order accuracy N',n)
    show('Order accuracy K',k)
    show('Order K-N exhaustive',k-n)
    show('Exhaustive minus sampled difference',k-n-p.diff('K-N',4096,'order'))


if __name__=='__main__':
    if sys.argv[1]=='pack':
        np.save(HERE/'orders.npy',np.stack([np.load(CACHE/f'order{s}.npy') for s in range(FIRST,FIRST+80)]))
    elif sys.argv[1]=='report':
        report()
    else:
        run(*map(int,sys.argv[1:]))
