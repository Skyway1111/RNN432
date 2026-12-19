"""Blind acquisition. Hash and replay the first and checkpoint training batches."""
from time import monotonic

from recipe import CACHE, DEV, STEPS, cohorts, digest, initial, np, th


def hidden_rms(w, first):
    # Unlabeled scale only. Accumulate all ten states of the first training batch.
    a = w[:,None,:16].astype(float)
    r = w[:,16:272].reshape(-1,16,16).astype(float)
    h = np.zeros((len(w),1024,16))
    ss = np.zeros((len(w),16))
    for x in first.transpose(2,0,1):
        h = np.maximum(0., h @ r.transpose(0,2,1) + x[:,:,None]*a)
        ss += np.sum(h*h, axis=1)
    return np.sqrt(ss/10240)


def batch(tr, stock_x, seeds):
    x = tr.x.cpu().numpy()
    independent = th.stack([stock_x(seed, tr.age-1) for seed in seeds])
    assert th.equal(tr.x, independent)
    return x, [digest(row) for row in x]


def collect(Chain, stock_x, seeds, warm, steps):
    assert np.unique(seeds).size == len(seeds) and len(set(warm)) == 1
    tr = Chain(seeds, int(warm[0]))
    states = [initial(seeds)]
    tr.start(states[0])
    tic = monotonic()
    tr.advance(1)
    first, sha = batch(tr, stock_x, seeds)
    hashes = [sha]
    for age in steps[1:]:
        while tr.age < age:
            tr.advance(min(int(age)-tr.age, 2**18))
            print('completed', tr.age, 'of', steps[-1], 'elapsed', round(monotonic()-tic, 3))
        states.append(tr.state())
        hashes.append(batch(tr, stock_x, seeds)[1])
    assert np.unique(hashes).size == len(seeds)*len(steps)
    hidden = np.stack([hidden_rms(z[:,0], first) for z in states], 1)
    state = np.stack(states, 1)
    print('matched per-seed stock input batches', len(seeds)*len(steps), 'state SHA256', digest(state))
    return dict(init=seeds, warmup=warm, state=state, hidden_rms=hidden,
                batch_sha256=np.array(hashes, dtype='S64').T)


def train(Chain, stock_x, name, block):
    seeds, warm = cohorts(name)
    idx = np.arange(len(seeds))
    if name == 'transfer':
        idx = np.argsort(warm, kind='stable')
    idx = np.split(idx, 2)[int(block)]
    print(name, 'block', block, 'models', len(idx), 'warmup', warm[idx[0]])
    raw = collect(Chain, stock_x, seeds[idx], warm[idx], STEPS)
    path = CACHE / f'{name}-{block}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            assert all(digest(f[k]) == digest(v) for k,v in raw.items())
        print('exact acquisition replay', path.name)
    else:
        temp = path.with_suffix('.partial.npz')
        np.savez(temp, **raw)
        temp.replace(path)
        print('saved', path.name)


def smoke(Chain, stock_x):
    seeds = np.arange(DEV+700, DEV+704)
    steps = np.array([0,8,32,64])
    warm = np.full(len(seeds), 16384)
    a = collect(Chain, stock_x, seeds, warm, steps)
    b = collect(Chain, stock_x, seeds[::-1], warm, steps)
    assert all(np.array_equal(a[k], b[k][::-1]) for k in a)
    print("blind acquisition smoke exact after reversing development seeds")
