"""Offline format, seed, scale and hash checks. No held forward pass."""
import sys

from acquire import hidden_rms
from recipe import DEV, HERE, digest, filehash, np, th


def stock(seed):
    th.random.default_generator.manual_seed(int(seed))
    rnn = th.nn.RNN(1, 16, nonlinearity="relu", bias=False, batch_first=True)
    output = th.nn.Linear(16, 10, bias=False)
    w = th.cat([p.detach().ravel() for p in (*rnn.parameters(), *output.parameters())])
    return rnn, w.numpy()


def scale_check():
    x = np.random.default_rng(DEV+950).standard_normal((2,1024,10)).astype('f')
    nets, weights = zip(*(stock(s) for s in (DEV+951, DEV+952)))
    ref = []
    with th.no_grad():
        for model, batch in zip(nets, x):
            h, _ = model.double()(th.from_numpy(batch).double()[...,None])
            ref.append(h.square().mean((0,1)).sqrt().numpy())
    assert np.allclose(hidden_rms(np.stack(weights), x), ref, atol=1e-13, rtol=1e-13)
    print("development hidden RMS agrees with independent float64 torch RNN")


def panel(name):
    if name == "ordinary":
        start, n = 5300000, 192
        warm = np.full(n, 16384)
    else:
        assert name == "transfer"
        start, n = 5301000, 48
        warm = np.random.Generator(np.random.PCG64(5179999)).permutation([8192]*24+[32768]*24)
    path = HERE / f'{name}.npz'
    with np.load(path, allow_pickle=False) as f:
        z = dict(f)
    schema = {'W': ((n,432), '<f4'), 'earlier': ((n,3,432), '<f4'),
              'm': ((n,4,432), '<f4'), 'v': ((n,4,432), '<f4'),
              'steps': ((4,), '<i8'), 'init': ((n,), '<i8'), 'data_keys': ((n,), '<i8'),
              'warmup': ((n,), '<i8'), 'batch_sha256': ((n,4), '|S64'),
              'rms': ((n,4), '<f8'), 'hidden_rms': ((n,4,16), '<f8')}
    assert schema == {k: (v.shape, v.dtype.str) for k,v in z.items()}
    assert np.array_equal(z['init'], np.arange(start, start+n))
    assert np.array_equal(z['data_keys'], z['init'])
    assert np.array_equal(z['steps'], [0,16384,65536,1048576])
    assert np.array_equal(z['warmup'], warm)
    assert not z['m'][:,0].any() and not z['v'][:,0].any()
    w = np.concatenate([z['earlier'], z['W'][:,None]], 1)
    assert all(np.array_equal(stock(i)[1], row) for i,row in zip(z['init'], w[:,0]))
    assert np.allclose(z['rms'], np.linalg.norm(w.astype(float),axis=2)/np.sqrt(432),
                       rtol=1e-14, atol=0, equal_nan=True)
    state = np.stack([w,z['m'],z['v']], 2)
    print(name, 'archive SHA256', filehash(path))
    for k in schema:
        print(name, k, z[k].shape, z[k].dtype.str, digest(z[k]))
    for j, idx in enumerate(np.split(np.argsort(warm, kind='stable'), 2)):
        print(name, 'block', j, 'state SHA256', digest(state[idx]))
    print(name, 'all initializations exact, nonfinite state rows retained',
          int((~np.isfinite(state).all((1,2,3))).sum()))
    return z['batch_sha256'].ravel()


if __name__ == '__main__':
    scale_check()
    if len(sys.argv) > 1:
        hashes = np.concatenate([panel(name) for name in sys.argv[1:]])
        assert np.unique(hashes).size == len(hashes)
        print('all sampled training batch hashes distinct', len(hashes))
