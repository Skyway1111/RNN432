"""One-command replication including the additional clean-trajectory prediction test."""
import argparse
import os
import resource
import time

import numpy as np
import torch

from core import CACHE
from run import COUNT, STAGES, block, digest, get, location, replay
from tangent import execute, predict

ORDER = ('cut', 'online', 'event', 'path', 'repeat', 'play')


def online(stage, starts, rerun=False):
    from hashlib import sha256
    t = time.process_time()
    h = sha256()
    for k, i in enumerate(starts, 1):
        bank = get('cut', i)
        for stream in range(2):
            if stage == 'online':
                row = predict(i, stream, bank, check=(i%24==0 or i==-1))
            else:
                row = execute(i, stream, get('online', i, stream))
            code = digest(row)
            target = location(stage, i, stream)
            if rerun:
                assert code == digest(get(stage, i, stream))
            else:
                np.savez(target, **row)
                target.with_suffix('.sha').write_text(code+'\n')
            h.update(code.encode())
        if k % 16 == 0 or k == len(starts):
            print(stage, i, 'count', k, 'CPU s', round(time.process_time()-t, 3), flush=True)
    print('replay' if rerun else 'acquire', stage, h.hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=(*ORDER, 'all', 'verify', 'replay', 'score'))
    parser.add_argument('lo', type=int, nargs='?', default=0)
    parser.add_argument('hi', type=int, nargs='?', default=COUNT)
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['OPENBLAS_NUM_THREADS']=='1'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    CACHE.mkdir(exist_ok=True)
    starts = range(args.lo, args.hi)
    for stage in ORDER:
        if args.step in ('all', stage):
            (block if stage in STAGES else online)(stage, starts)
    if args.step in ('all', 'verify'):
        from verify import check
        check(starts)
    if args.step in ('all', 'replay'):
        cases = [starts[0], starts[len(starts)//2], starts[-1]]
        replay(cases)
        for stage in ('online', 'play'):
            online(stage, cases, rerun=True)
    if args.step in ('all', 'score'):
        from report import report
        from online_score import report_online
        report(starts)
        report_online(starts)
    print('CPU s, peak KiB', round(time.process_time(), 4), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main()
