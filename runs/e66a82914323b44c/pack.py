"""Seal blocks in ascending initialization order. Never overwrite an existing panel."""
import sys

from recipe import CACHE, HERE, STEPS, cohorts, digest, filehash, np


def pack(name):
    blocks = []
    for i in range(2):
        with np.load(CACHE / f'{name}-{i}.npz', allow_pickle=False) as part:
            blocks.append(dict(part))
    raw = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    order = np.argsort(raw['init'])
    data = {k: v[order] for k, v in raw.items()}
    seeds, warm = cohorts(name)
    assert np.array_equal(data['init'], seeds) and np.array_equal(data['warmup'], warm)
    state = data.pop('state')
    w = state[:,:,0]
    data.update(W=w[:,-1], earlier=w[:,:-1], steps=STEPS, m=state[:,:,1], v=state[:,:,2],
                data_keys=seeds, rms=np.sqrt(np.mean(w.astype(float)**2, axis=2)))
    path = HERE / f'{name}.npz'
    temp = CACHE / f'{name}.npz'
    np.savez(temp, **data)
    if path.exists():
        assert filehash(temp) == filehash(path)
        print('byte-exact repack', path.name)
    else:
        temp.replace(path)
    print(name, len(w), 'archive SHA256', filehash(path))
    print(name, 'W SHA256', digest(data['W']))


if __name__ == '__main__':
    pack(sys.argv[1])
