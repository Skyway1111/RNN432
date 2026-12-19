"""After warmup, restore ordinary gradients and continue on the very same stream."""
import argparse

from study import blocks, save
from experiment import *

LATE = [17408,18432,20480,24576,28672,32768]
LATER = [40960,49152,65536]
MAJOR = 'N L R H M G norm half BL BH turn bend'.split()


def ordinary(state, rng, start, times):
    n = len(state)
    train = tiny._kernel()
    release = np.zeros((n,2), np.int32)
    out = np.empty((BLOCK,n,10))
    final = []
    for t in range(start,times[-1],BLOCK):
        batch = rng.standard_normal((BLOCK,2,BS))
        train(t,BLOCK,n,batch,state,out,release)
        if t+BLOCK in times:
            final.append(state[:,0].copy())
    assert np.isfinite(state).all() and len(final)==len(times)
    return np.stack(final)


def extend(z, i, later):
    rng = np.random.default_rng(0)
    rng.bit_generator.state = json.loads(str(z['last_rng'][i]))
    state = z['endstate'][i].copy()
    end = ordinary(state, rng, END, LATE)
    row = dict(seed=z['seed'][i], end=end, support=sides(end))
    if later:
        selected = [ARMS.index(m) for m in MAJOR]
        more = ordinary(state[selected],rng,LATE[-1],LATER)
        row.update(more=more, later=sides(more))
    return row


def follow(root, n, long):
    assert n%16==long%16==0 and 0<=long<=n
    tiny._kernel()
    with ThreadPoolExecutor(2) as pool:
        for j in range(0,n,16):
            path = root/f'follow-{j:04}.npz'
            if path.exists():
                continue
            tick = time.process_time()
            z = dict(np.load(root/f'main-{j:04}.npz'))
            rows = list(pool.map(lambda i:extend(z,i,j<long),range(len(z['seed']))))
            save(path,stack(rows),tick)


def pack(root):
    files = blocks(root,'follow')
    parts = [dict(np.load(f)) for f in files]
    return {k:np.concatenate([z[k] for z in parts if k in z]) for k in parts[0]}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('n',type=int)
    parser.add_argument('long',type=int)
    args = parser.parse_args()
    follow(args.root,args.n,args.long)
