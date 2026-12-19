"""With no arguments run everything. Block names keep local caches for lease-sized runs."""
import hashlib
import os
import resource
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import gauge as g

BASE = [f'base{i:02}' for i in range(32)]
LONG = [f'long{i}' for i in range(8)]
DOSE = [f'dose{i:02}' for i in range(19)]
PROJECT = [f'proj{i:02}' for i in range(19)]
PRECISION = ['torch'] + [f'torch{i}' for i in range(1, 8)]
OUTLIERS = {831221: ('DS', 'ES'), 831282: ('NS',), 831568: ('RS',), 831580: ('RS',)}
BLOCKS = [*BASE, 'repeat', 'batch', *LONG, *DOSE, 'outlier', *PRECISION, 'late', *PROJECT]


def setup():
    designs = {s: g.design(g.init(s)) for s in g.SEEDS}
    selected = [s for s, (_, n, _) in designs.items() if n]
    sha = hashlib.sha256()
    for _, _, arms in designs.values():
        for name in g.NAMES:
            if name in arms:
                sha.update(name.encode('ascii')+np.asarray(arms[name]).tobytes())
    counts = [sum(n == k for _, n, _ in designs.values()) for k in range(3)]
    print('Design SHA256', sha.hexdigest(), 'feasibility counts', counts, 'balanced',
          sum('NB' in arms for _, _, arms in designs.values()), file=sys.stderr, flush=True)
    return designs, selected, sha.hexdigest()


def block(tmp, lib, key, designs, selected, digest):
    if key.startswith('base'):
        i = BASE.index(key)
        seeds = g.SEEDS[32*i:32*i+32]
        mode = 'base'
    elif key.startswith('long'):
        i = LONG.index(key)
        seeds = selected[2*i:2*i+2]
        mode = 'long'
    elif key.startswith(('dose', 'proj')):
        import dose
        import extra
        mode = key[:4]
        i = int(key[4:])
        seeds = selected[32*i:32*i+32]
    elif key == 'outlier':
        seeds, mode = list(OUTLIERS), key
    elif key in PRECISION:
        i = PRECISION.index(key)
        seeds, mode = selected[8*i:8*i+8], 'torch'
    elif key == 'late':
        import extra
        seeds, mode = [831009], key
    else:
        seeds, mode = selected[:64 if key == 'batch' else 8], key
    def run(s):
        if mode == 'dose':
            return dose.replay(lib, s, designs[s])
        if mode == 'proj':
            return extra.proposed(lib, s, designs[s])
        if mode == 'outlier':
            j, count, arms = designs[s]
            return g.replay(lib, s, (j, count, {k: arms[k] for k in OUTLIERS[s]}), mode)
        return g.replay(lib, s, designs[s], mode)
    t, wall = time.process_time(), time.perf_counter()
    timeline = []
    if key == 'late':
        meta, timeline, events, path = extra.trace_escape(lib, designs)
    elif mode == 'torch':
        from check import torch_replay
        meta, path, events = torch_replay(seeds, designs)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            meta, path, events = map(np.concatenate, zip(*pool.map(run, seeds)))
    cost = [time.process_time()-t, time.perf_counter()-wall, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]
    np.savez(tmp/key, meta=meta, path=path, events=events, cost=cost, digest=digest, timeline=timeline)
    print(f'{key} n={len(seeds)} arms={len(meta)} CPU={cost[0]:.2f}s wall={cost[1]:.2f}s peak={cost[2]}KiB',
          file=sys.stderr, flush=True)


def main(tmp, parts):
    g.torch.set_num_threads(1)
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    lib = g.build(tmp)
    if not parts or parts == ['report']:
        from check import checks
        checks(lib)
    args = setup()
    if parts != ['report']:
        for key in parts or BLOCKS:
            assert key in BLOCKS
            block(tmp, lib, key, *args)
    if not parts or parts == ['report']:
        from report import report
        report(tmp, lib, *args)


if __name__ == '__main__':
    if sys.argv[1:]:
        private = g.HERE/'.cache'
        private.mkdir(exist_ok=True)
        main(private, sys.argv[1:])
    else:
        with tempfile.TemporaryDirectory(dir=g.HERE) as work:
            main(Path(work), [])
