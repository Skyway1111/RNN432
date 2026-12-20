"""Propose orders using only the initial weights and known block distributions."""
import hashlib
import sys

from common import (B, H, K, L, ORDERS, ROOT, SPAN, STRIDE, Y, np, order_string,
                    pool, process_time, reps, run, select, start)

N = 256
FIRST = 5591000
METHODS = ('moment', 'frozen', 'sign', 'short-v', 'no-m', 'twelve', 'gap', 'CE', 'margin',
           'greedy', 'random', 'wrong-start')
ROW = {tuple(p): i for i, p in enumerate(ORDERS)}
LATIN = np.sort([ROW[tuple((base[::d]+s)%K)] for base in [np.array([0,2,4,1,5,3])]
                 for s in range(K) for d in (1,-1)])


def features(w, x):
    a, r, d = w[:2], w[2:6].reshape(2,2), w[8:]-w[6:8]
    h = np.maximum(0, x[..., 0, None]*a)
    z = np.maximum(0, h @ r.T + x[..., 1, None]*a) @ d
    margin = np.sign(x[..., 0]-x[..., 1])*z
    gap = abs(x[..., 1]-x[..., 0])/np.linalg.norm(x, axis=-1)
    return gap.mean(1), np.logaddexp(0, -margin).mean(1), margin.mean(1)


def greedy(state, x, largest):
    # One greedy order with a representative rollout at each decision.
    w, order = state[0], []
    for j in range(K-1):
        loss = features(w, x[:-1])[1]
        candidates = [b for b in range(K) if b not in order]
        order.append((max if largest else min)(candidates, key=lambda i:loss[i]))
        if j<K-2:
            p = np.array([order], np.int32)
            w = run(state, x, p, mode=1, horizon=L*(j+1))[1][0,0]
    return ROW[tuple(order+[next(b for b in range(K) if b not in order)])]


def forecast(seed):
    p, clocks, times, loads = [], [], [], []
    state = start(seed)
    for mode in (1, 2, 3, 4, 5, 6):
        t = process_time()
        mini = mode==6
        ids = LATIN if mini else np.arange(len(ORDERS))
        x = reps(pairs=4 if mini else 6)
        pred, _, _, _, steps, inner = run(state, x, ORDERS[ids], 1 if mini else mode,
                                         32 if mini else STRIDE)
        picks = ids[select(pred[:,1])]
        clocks.append((process_time()-t, inner))
        p.append(picks)
        loads.append((steps, len(x)*x.shape[1] if mode==2 else steps*x.shape[1]))
        if not mini:
            times.append(pred[:,1,1].astype(np.int16))
    t = process_time()
    gap, loss, margin = features(state[0], reps()[:-1])
    for values in (-gap, -loss, margin):
        q = np.argsort(values, kind='stable')
        i, j = ROW[tuple(q)], ROW[tuple(q[::-1])]
        p.append([i, j, j])
    controls = process_time()-t
    t = process_time()
    i, j = (greedy(state, reps(), flag) for flag in (True,False))
    p.append([i,j,j])
    greedy_clock = process_time()-t
    p.append(np.random.default_rng([seed, 4]).choice(len(ORDERS), 3, replace=False))
    return np.asarray(p, np.int16), np.array(times), np.array(clocks), loads, (controls,greedy_clock)


def digest(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(x.tobytes())
    return h.hexdigest()


def design(first=FIRST,n=N):
    assert n%2==0
    rows = [forecast(first+i) for i in range(n)]
    picks, pred, clocks, loads, ctl = map(np.array, zip(*rows))
    picks = np.concatenate([picks, picks[np.arange(n)^1,:1]], axis=1)
    print('prediction lock',first,n, 'SHA256 int16LE(picks then times)',digest(picks,pred))
    print('methods', *METHODS)
    print('updates and examples', loads[0].tolist())
    print('mean CPU inclusive/inner',clocks.mean(0).tolist(),'controls/greedy',ctl.mean(0).tolist())
    np.savez_compressed(ROOT/'tmp'/f'design{first}.npz', picks=picks, pred=pred, clocks=clocks,
                        loads=loads[0], controls=ctl)


if __name__=='__main__':
    design(*map(int,sys.argv[1:]))
