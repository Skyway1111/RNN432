"""Ages, treatments, random streams and replay-safe storage."""
from hashlib import sha256
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE/'.cache'
START, DEV, GROUP, COUNT = 5420000, 5428000, 64, 192
AGES = (8192, 16384, 65536)
GRID = (0, 8, 32, 128, 512, 640, 1024, 2560)
# T means lower T. Lowercase isolates one linear response holding its partner fixed.
BASE = ('D','T','M','d','t','U','C','S','A','L')
ARMS = ('N',*BASE,'eD','eT','ed','et','pD','pT','pM')
NCAL, NDOSE, NQ, NI = 4096, 8192, 4096, 8192
RIDGE, CAP = .001, .25

def digest(*values):
    h = sha256()
    for v in values:
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()

def read(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)

def store(path, **data):
    for k,v in data.items():
        assert np.isfinite(v).all(), (path,k)
    if path.exists():
        old = read(path)
        assert old.keys()==data.keys()
        for k,v in data.items():
            np.testing.assert_array_equal(v,old[k],err_msg=k)
        verb = 'replay'
    else:
        tmp = path.with_suffix('.partial.npz')
        np.savez(tmp, **data)
        tmp.rename(path)
        verb = 'saved'
    print(verb,path.name,digest(*data.values()))

def file(kind, j, age=0, rep=0):
    return CACHE/f'{kind}_{j}_{age}_{rep}.npz'
