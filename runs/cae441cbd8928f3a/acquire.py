"""Exhaust every order, preserve censoring, and intervene at the common tail."""
import sys
from common import (B, H, K, L, ORDERS, ROOT, SPAN, Y, np, pool, process_time,
                    run, start, suffix)
from design import FIRST, N, digest

SWAPS = ('base', 'W', 'mv', 'm', 'v', 'a', 'R', 'O')


def transplant(release, tail):
    pairs = np.repeat(release[None], len(SWAPS), axis=0)
    for pair, (rows, cols) in zip(pairs[1:], (
        (0, slice(None)), (slice(1,3), slice(None)), (1, slice(None)), (2, slice(None)),
        (0, slice(0,2)), (0, slice(2,6)), (0, slice(6,10)))):
        pair[:,rows,cols] = release[::-1,rows,cols]
    out, _ = suffix(pairs.reshape(-1,3,10), tail)
    return out.reshape(-1,2,12)


def trap(states, sign):
    w, m = states[:,:2].transpose(1,0,2)*sign
    return ((w[:,:2]>0) & (w[:,8:]<w[:,6:8]) & (m[:,:2]<=0)
            & (m[:,6:8]<=0) & (m[:,8:]>=0)).all(1)


def audit_one(seed, picks, horizon=H):
    s = start(seed)
    t = process_time()
    x = pool(seed,horizon=horizon)
    setup = process_time()-t
    out, release, end, _, steps, cpu = run(s,x,horizon=horizon)
    # Always rerun a full path without prefix sharing, with one order per seed.
    idx = picks[0,0]
    direct, dr, de, _, _, single = run(s,x,ORDERS[[idx]],horizon=horizon)
    for tree, one in ((out,direct),(release,dr),(end,de)):
        np.testing.assert_array_equal(tree[idx],one[0])
    j = out[:,1,5].argmin()
    worst = out[j,1,5]
    if worst<=0:
        print('UNRESOLVED threshold',seed, j, worst,out[j,1,6],flush=True)
    obs = out[:,1]
    interventions = transplant(release[picks[0,:2]], x[K*L:])
    verified = np.stack([trap(end,q) for q in (1,-1)],axis=1)
    acts = np.array([steps,cpu,single,setup,worst,j,out[j,1,6],obs[:,7].max(),
                     interventions[:,:,5].min()])
    fields = dict(counts=obs[:,[0,1,9,10,11]].astype(np.int16), early=out[:,0,1].astype(np.int16),
                  final=obs[:,4], interventions=interventions,
                  trap=verified, costs=acts)
    return fields


def collect(first=FIRST, n=N, horizon=H):
    designs = np.load(ROOT/'tmp'/f'design{first}.npz')
    picks = designs['picks']
    print('reading design',digest(picks, designs['pred']),'first',first,'n',n,'H',horizon,flush=True)
    path=ROOT/'tmp'/f'raw{first}_{horizon}'
    path.mkdir(exist_ok=True)
    for i in range(n):
        name = path/f'{i}.npz'
        if not name.exists():
            records = audit_one(first+i,picks[i],horizon)
            np.savez(name,**records)
        if i%16==15 or i+1==n:
            print('finished',i+1,'CPU',round(process_time(),3),flush=True)
    merged = {}
    for i in range(n):
        with np.load(path/f'{i}.npz') as row:
            for key in row.files:
                merged.setdefault(key,[]).append(row[key])
    dest = ROOT / 'tmp' / f'proof{first}_{horizon}.npz'
    np.savez_compressed(dest,**merged)
    print('saved',dest.name,'bytes',dest.stat().st_size,flush=True)


if __name__=='__main__':
    collect(*map(int,sys.argv[1:]))
