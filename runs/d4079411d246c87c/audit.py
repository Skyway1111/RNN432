"""Independent CPU recount. Replay full sequences, rank inputs directly, edit final hidden states."""
import resource
import sys
import time

import numpy as np
import torch as th
from scipy.special import ndtr, ndtri
from archive import GRID, POST
from spec import HERE, SPLIT, SWITCH, TEST, TIMES


def quartets(seed, n, position=9):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n,9))
    row = np.arange(n)
    b,a = np.argsort(x,axis=1)[:, -2:].T
    m, s = x[row,a], x[row,b]
    h, l = ndtr(-m), ndtr(s)
    x2 = x.copy()
    x2[row,a], x2[row,b] = s, m
    lo = ndtri(rng.random(n)*l)
    rng.random(n)  # one uniform placeholder per high suffix, replaced by its record
    rng.integers(1,size=n)
    hi = ndtri(rng.uniform(ndtr(m),1))
    assert (lo<s).all() and (hi>m).all()
    inputs = np.array([np.insert(u,position,v,axis=1) for u in (x,x2) for v in (hi,lo)])
    y = inputs.argsort(axis=2)[:, :, -2]
    assert (y[0]==y[3]).all() and (y[1]==y[2]).all() and (y[0]!=y[1]).all()
    weights = np.minimum(h,l)
    return tuple(map(th.from_numpy, [inputs.reshape(-1,10), y, weights/weights.sum(), h/h.sum(), l/l.sum()]))


def forward(w, x):
    wi, wh, wo = th.from_numpy(w).double().split([16,256,160])
    hidden = th.relu(x[:,:1]*wi)
    wh = wh.view(16,16).T
    for t in range(1,10):
        hidden = th.addmm(x[:,t:t+1]*wi, hidden, wh).relu_()
    return hidden, wo.view(10,16)


def recount(w, pack, gate=False):
    x,y,mass,high,low = pack
    h, read = forward(w, x)
    z = (h @ read.T).view(4,-1,10)
    yy = y.unsqueeze(-1)
    def strict(z):
        best, k = z.topk(2,dim=-1)
        return (k[:,:,0]==y) & (best[:,:,0]>best[:,:,1])
    def joint(z):
        return mass @ strict(z).all(0).double()
    out = [joint(z)]
    if gate:
        # Swapping the two target indices is [1,0,3,2].
        d = (z.gather(2,yy)-z.gather(2,yy[[1,0,3,2]])).squeeze(2)
        ok = strict(z)
        best, k = z.topk(2, dim=-1)
        alt = (k[:,:,0] == y[[1,0,3,2]]) & (best[:,:,0] > best[:,:,1])
        out += [mass @ (d>0).all(0).double(), high @ ok[::2].double().mean(0),
                low @ ok[1::2].double().mean(0), high @ alt[::2].double().mean(0), mass @ d.sum(0)]
        wi = th.from_numpy(w[:16]).double()
        spread = (read[:9,None] - read[None,:9]).square().sum((0,1))
        i = int((wi.square()*spread).argmax())
        f = h[:,i].reshape(4,-1)
        delta = (f[0]-f[1])-(f[2]-f[3])
        obs = read[y[0],i]-read[y[1],i]
        contrib = mass @ (obs * delta)
        bound = mass @ (obs.abs()*wi[i].abs()*(x.view(4,-1,10)[0,:,9]-x.view(4,-1,10)[1,:,9]))
        out += [contrib/bound, th.tensor(float(i)), contrib, bound]
        edited = []
        for direction in ([1,-1,-1,1],[1,1,-1,-1],[-1,-1,1,1]):
            h2 = h.clone()
            h2[:,i] -= (th.tensor(direction)[:,None]*delta/4).flatten()
            edited.append(joint((h2 @ read.T).view_as(z)))
        out += [edited[0], (edited[1]+edited[2])/2]
    return th.stack(out).numpy()


def audit(full=False, cap=None):
    start = time.monotonic()
    with np.load(HERE / 'scores.npz') as z:
        fields = z['fields'].tolist()
        scores = z['scores'][0,:cap]
        assert np.array_equal(z['times'], TIMES)
    with np.load(HERE / 'weights.npz') as z:
        pre, post = z['pre'][:cap], z['post'][:cap]
    cols = [fields.index(k) for k in 'R10 pair H L old2H I G receiver Ii bound Rcut Rsham'.split()]
    peak, count = 0., 0
    def compare(w, pack, expected, gate=False):
        nonlocal peak, count
        actual = recount(w, pack, gate)
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
        peak = max(peak, abs(actual-expected).max())
        count += len(actual)
    for j in (9,8):
        pack = quartets(TEST,65536,j)
        for seed in range(len(pre)):
            for a in range(3):
                use = cols if j == 9 else [fields.index('R9')]
                compare(pre[seed,a,-1], pack, scores[seed,a,SPLIT,use], j==9)
        print(f'Independent torch CPU j={j+1}, Nprefix=65536, seeds={len(pre)}, all 3 teachers passed at t0')
    x = th.from_numpy(np.random.default_rng(TEST+1).standard_normal((65536,10)))
    y = x.topk(2,1).indices[:,1]
    for seed in range(len(pre)):
        for a in range(3):
            h,read = forward(pre[seed,a,-1],x)
            best,k = (h @ read.T).topk(2,1)
            acc = ((k[:,0]==y) & (best[:,0]>best[:,1])).double()
            actual = np.array([acc.mean().item(), acc[y==9].mean().item()])
            expected = scores[seed,a,SPLIT,[fields.index('acc'),fields.index('middle')]]
            np.testing.assert_array_equal(actual,expected)
            count += 2
    print('Ordinary iid accuracy and middle-event accuracy exact for all three teachers at t0')
    pack = quartets(TEST,16384)
    for seed in range(len(pre)):
        if full:
            for a in range(3):
                for w,t in zip(pre[seed,a,:-1], GRID[:-1]):
                    compare(w, pack, scores[seed,a,np.searchsorted(TIMES,t),:1])
        for a in range(4):
            for w,t in zip(post[seed,a], POST):
                if t-SWITCH in (256,4096,SWITCH):
                    compare(w, pack, scores[seed,a,np.searchsorted(TIMES,t),:1])
    ninth = quartets(TEST,16384,8)
    with np.load(HERE/'scores.npz') as data, np.load(HERE/'weights.npz') as saved:
        for name,key,offset in [('cross','extra',0),('hard','sample',1)]:
            if name not in data:
                continue
            base = data[name][:cap]
            shots = saved[key][:cap]
            arms = data[key+'_arms']
            for seed in range(len(pre)):
                for i,(a,b) in enumerate(arms):
                    row = base[seed,a,b-offset,-1]
                    compare(shots[seed,i],pack,row[cols],True)
                    compare(shots[seed,i],ninth,row[[fields.index('R9')]])
            print(f'{name} final paired switches, both positions and gate edits verified on {len(shots)*len(arms)} snapshots')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f'R10 at +256,+4096,+65536 all four arms passed. Timing grid={full}.')
    print(f'{count} recounts, max |error|={peak:.3g}, wall={time.monotonic()-start:.3f}s, RSS_peak={rss:.1f}MiB')
    assert rss < 2100


if __name__ == '__main__':
    audit('--full' in sys.argv, 1 if '--smoke' in sys.argv else None)
