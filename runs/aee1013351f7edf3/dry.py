"""Exercise score, release and report code on mock paths assembled from development runs."""
from contextlib import redirect_stdout
import io

import numpy as np

from az.field import pack
from az.zoo import checkpoint
from audit import verify_math
from exchange import KEYS
from fit import setup
from report import behavior, movement
from score import score
from hard import run

setup()
verify_math()
run(0, pilot=True)
rng = np.random.default_rng(875093)
starts = np.stack([pack(checkpoint(s,2**24)) for s in [0,1]])
def fake(*shape):
    a = starts.reshape(2,*[1]*len(shape),432)
    return a+rng.normal(scale=1e-3, size=(2,*shape,432))
raw = dict(weights=fake(len(KEYS)), forecast=fake(6,3), post=fake(5,3),
           hard=fake(2,2), seeds=np.arange(2))
metrics = score(raw)
log = io.StringIO()
with redirect_stdout(log):
    behavior(raw, metrics)
    movement(raw)
assert 'nan' not in log.getvalue().lower()
print(len(metrics), 'finite metric arrays and full report on mock paths, hard teacher check passed')
