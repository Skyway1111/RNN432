"""Deterministic paired and solitary replays, including fresh prefix selection and stock continuation."""
from experiment import *
from follow import LATE, LATER, MAJOR, extend
from study import sample


def audit(z, i, start, stock_to=END, f=None, alt=None):
    seed = int(z['seed'][i])
    u = z['stratum'][i]==4
    observed = prefix(seed,start)
    meta = sample(stack([observed]),0,u)
    for k, x in meta.items():
        np.testing.assert_array_equal(z[k][i],x)
    s = run_trial(meta)
    for k, x in s.items():
        np.testing.assert_array_equal(z[k][i],x)
    checkpoints = [END] if stock_to==END else [END,*LATE]
    if stock_to>LATE[-1]:
        checkpoints += LATER
    release = RELEASE[int(u):int(u)+1]
    native = tiny.train(start,seed+3100000,steps=stock_to,release=release)
    np.testing.assert_array_equal(native[CUT,0],meta['state'][0])
    np.testing.assert_array_equal(native[PROBES,0],z['probe'][i,:,0])
    np.testing.assert_array_equal(native[END,0],z['endstate'][i,0,0])
    if stock_to>END:
        late = extend(z,i,stock_to>LATE[-1])
        for k, x in late.items():
            np.testing.assert_array_equal(f[k][i],x)
        np.testing.assert_array_equal(native[LATE,0],f['end'][i,:,0])
    if stock_to>LATE[-1]:
        np.testing.assert_array_equal(native[LATER,0],f['more'][i,:,0])
    if alt is not None and i<len(alt['seed']):
        modes = [ARMS.index(k) for k in alt['names']]
        for k,x in run_trial(meta,modes,alt=True).items():
            np.testing.assert_array_equal(alt[k][i],x)
    print('bitwise primary replay index/seed, stock to, independent suffix',i,seed,
          checkpoints[-1],alt is not None and i<len(alt['seed']),flush=True)


def solo(z, ix):
    for i in ix:
        meta = elements(z,i)
        for key in ('L','R','H','bend'):
            j = ARMS.index(key)
            single = run_trial(meta,[j])
            np.testing.assert_array_equal(z['endstate'][i,j],single['endstate'][0])
            np.testing.assert_array_equal(z['events'][i,j],single['events'][0])
            np.testing.assert_array_equal(z['twin'][i,j],single['twin'][0])
        print('Independent single-rule execution exact L/R/H/bend',int(z['seed'][i]))


def main(dest):
    z = dict(np.load(dest/'evidence.npz'))
    f = dict(np.load(dest/'restored.npz'))
    alt = dict(np.load(dest/'alternate.npz'))
    fixed = [0,1,17,35,129,191,320,383,384,480,576,672]
    changes = np.flatnonzero(z['grid'][:384,-1,3]!=z['grid'][:384,-1,1])
    saved = np.flatnonzero(f['support'][:,-1,3]!=f['support'][:,-1,1])
    indices = sorted(set(fixed+changes[:3].tolist()+saved[:2].tolist()))
    print('Fixed indices',fixed,'supplement outcome-selected',sorted(set(indices)-set(fixed)))
    # Torch initialization uses a process-wide generator. Finish it before entering the pool.
    starts = {i:tiny.initial(int(z['seed'][i])) for i in indices}
    forecast, _ = design(np.stack(list(starts.values())))
    assert (forecast[:,0]!=forecast[:,1]).all()
    print('Serial initialization exact forecast disagreements',len(starts),flush=True)
    build()
    def task(i):
        stop = LATER[-1] if i< len(f.get('later',())) and i in (0,1) else LATE[-1] if i<len(f['seed']) else END
        audit(z,i,starts[i],stop,f,alt if i in (0,1,17,35) else None)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(task,indices))
    solo(z,indices[:2])
    print('All replay fields exact across',len(indices),'starts')


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
