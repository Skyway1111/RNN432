"""No arguments runs all checks, replays and scoring. Optional parts split work for lease renewal."""
import hashlib
import resource
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import replay as r

FULL = r.LONG + [2**i for i in range(17, 21)]
BLOCKS = [f'base{i:02d}' for i in range(16)] + ['batch', 'repeat'] + [f'long{i}' for i in range(8)]


def design():
    initial = {s: r.arms(r.init(s)) for s in r.SEEDS}
    digest = hashlib.sha256(np.concatenate([x for x, _ in initial.values()]).tobytes()).hexdigest()
    return initial, digest


def specification(key, initial):
    if key.startswith('base'):
        i = int(key[4:])
        return r.SEEDS[i*32:i*32+32], r.LONG if i < 2 else r.STEPS
    if key == 'batch':
        return r.SEEDS[:64], r.STEPS
    if key == 'repeat':
        return [s for s, (x, _) in initial.items() if len(x) == 3][:8], r.STEPS
    i = int(key[4:])
    return r.SEEDS[i*4:i*4+4], FULL


def run_block(tmp, lib, key, initial, digest):
    seeds, steps = specification(key, initial)
    offset = 2000000 if key == 'batch' else 1000000
    t, u = time.process_time(), time.perf_counter()

    def one(s):
        starts, j = initial[s]
        weights, first, stable = r.replay(lib, starts, s+offset, steps)
        meta = [[s, s+offset, arm, j, f, h] for arm, (f, h) in enumerate(zip(first, stable))]
        return meta, weights

    with ThreadPoolExecutor(max_workers=2) as pool:
        meta, weights = map(np.concatenate, zip(*pool.map(one, seeds)))
    cpu, wall = time.process_time()-t, time.perf_counter()-u
    cost = [cpu, wall, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]
    np.savez(tmp / key, meta=meta, steps=steps, weights=weights, cost=cost, digest=digest)
    print(f'{key} starts={len(seeds)} arms={len(weights)} steps={steps[-1]} cpu={cpu:.2f}s wall={wall:.2f}s peak={cost[-1]}KiB', file=sys.stderr, flush=True)


def main(tmp, parts):
    initial, digest = design()
    print('start bytes SHA256', digest, file=sys.stderr, flush=True)
    lib = r.build(tmp)
    if not parts or parts in (['check'], ['report']):
        from evaluate import check_loss
        print(r.check_training(lib))
        print(check_loss(), flush=True)
        if parts == ['check']:
            return
    if parts != ['report']:
        for key in parts or [*BLOCKS, 'torch']:
            if key == 'torch':
                t, wall = time.process_time(), time.perf_counter()
                weights = r.torch_replay(initial)
                cost = [time.process_time()-t, time.perf_counter()-wall, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]
                np.savez(tmp / key, weights=weights, cost=cost, digest=digest)
                print('torch cross-check', cost, file=sys.stderr)
            else:
                assert key in BLOCKS
                run_block(tmp, lib, key, initial, digest)
    if not parts or parts == ['report']:
        from evaluate import report
        report(tmp, BLOCKS, initial, digest, FULL, lib)


if __name__ == '__main__':
    if sys.argv[1:]:
        private = r.HERE / '.cache'
        private.mkdir(exist_ok=True)
        main(private, sys.argv[1:])
    else:
        with tempfile.TemporaryDirectory(dir=r.HERE) as work:
            main(Path(work), [])
