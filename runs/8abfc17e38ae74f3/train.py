"""Ordinary trajectories. Store state every 256 updates for cutoff features and first passage."""
from pathlib import Path
import time, sys
import numpy as np
from az import learner

ROOT = Path(__file__).resolve().parent
WORK = ROOT/'work'
D = 16
STEP = 256
END = 32768
R = slice(16,272)

def rng(seed, *args):
    return np.random.Generator(np.random.PCG64([seed, *args]))

def run(i, end=END, sibling=False):
    g = rng((5672000 if sibling else 5671000)+i)
    state = learner.initial(5670000+i)
    out = [state.copy()]
    for t in range(0, end, STEP):
        x = g.standard_normal((STEP,10,1024), dtype=np.float32)
        learner.advance(state,t,x)
        out.append(state.copy())
    return np.asarray(out)

def name(i, sibling=False):
    return WORK/f'{"sib" if sibling else "traj"}{i:03d}.npy'

def load(i, sibling=False):
    return np.load(name(i,sibling),mmap_mode='r')

def main(start, stop, end=END, sibling=0):
    n_ex = n_edges = 0
    total = energy = 0.
    for i in range(start,stop):
        tick = time.process_time()
        h = run(i,end,sibling)
        np.save(name(i,sibling),h)
        r = h[-1,0,R].astype(float)
        neg = r < -3
        n_ex += neg.any()
        n_edges += neg.sum()
        total += r@r
        energy += r[neg]@r[neg]
        print(i, end, 'cpu %.3f'%(time.process_time()-tick), 'min %.3f'%r.min(),
              'entries', [(int(j//D),int(j%D),round(float(r[j]),2)) for j in np.flatnonzero(neg)],
              'cumulative', n_ex,n_edges,n_edges/(i-start+1)/256,energy/total)
if __name__ == '__main__':
    main(*map(int,sys.argv[1:]))
