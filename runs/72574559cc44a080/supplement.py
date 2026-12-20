"""Per-start tables for the exploratory probes."""
from hashlib import sha256
import sys
import time

import numpy as np

import damage
import edit
from panel import HERE, learners
import stress


def collect(quick):
    seeds, ws = learners(quick)
    for name, probe in [('stress', stress.probe), ('edits', edit.probe), ('damage', damage.probe)]:
        start = time.process_time()
        rows = []
        for i, w in enumerate(ws):
            rows.append(probe(w, i, quick))
            if i % 64 == 0 or i+1 == len(ws):
                print(name, i+1, 'cpu', time.process_time()-start, flush=True)
        keys = list(rows[0])
        data = np.array([[r[k] for k in keys] for r in rows])
        assert np.isfinite(data).all()
        print('dims, sha256', data.shape, sha256(data.tobytes()).hexdigest())
        if not quick:
            np.savez_compressed(HERE/f'{name}.npz', seeds=seeds, keys=keys, data=data)


if __name__ == '__main__':
    collect('quick' in sys.argv)
