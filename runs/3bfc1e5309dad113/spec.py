"""Common inputs and evidence format for promotion-force."""
from hashlib import sha256
from pathlib import Path
import os
import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get('PROMOTION_CACHE',ROOT/'.cache'))
CACHE.mkdir(exist_ok=True)
T0, BATCH, FIRST = 16384, 1024, 973000
STEPS = np.array([1,4,8,16,32,64,256,1024,2048])
R = slice(16,272)
# A bit set means native labels on B, L or O (weights 4,2,1).
PATHS = ('T','O','L','LO','B','BO','BL','N')
MASKS = ('bottom','top','direct','size','power','random','lowDose','highDose')
H_MASKS = ('bottomH','topH','bottomNow','topNow','lowH','highH')
ARMS = PATHS + MASKS + ('repeatT','repeatN')


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def rate(i):
    return .01*(min(1.,i/T0)*max(.01,.01**(2*i/2**20)))


def save(stage, seed, check=False, **values):
    path = CACHE/f'{stage}{seed}.npz'
    if check:
        with np.load(path) as f:
            assert list(f) == list(values)
            for k,v in values.items():
                np.testing.assert_array_equal(v,f[k],err_msg=f'{stage}{seed} {k}')
    else:
        np.savez(path,**values)
    return sha256(''.join(digest(v) for v in values.values()).encode()).hexdigest()


def load(stage,seed):
    with np.load(CACHE/f'{stage}{seed}.npz') as f:
        return dict(f)
