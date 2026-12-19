"""Run phases from the repository root with the protocol environment and PYTHONPATH=."""
import argparse
from hashlib import sha256
import os
import resource
import time

import numpy as np
import torch

from core import CACHE, ROOT, STOP, freeze, prefix
from events import detect
from follow import follow, repeat

COUNT = 192
STAGES = ('cut', 'event', 'path', 'repeat')
CASES = ((0, False), (1, False), (0, True), (1, True))


def location(stage, i, stream=0, single=False):
    key = f'{stage}{i}.{stream}.{int(single)}'
    return CACHE/f'{key}.npz'


def get(stage, i, stream=0, single=False):
    with np.load(location(stage, i, stream, single)) as data:
        return dict(data)


def digest(row):
    h = sha256()
    for key, v in sorted(row.items()):
        a = np.ascontiguousarray(v)
        assert np.isfinite(a).all(), key
        h.update(f'{key} {a.dtype} {a.shape}'.encode())
        h.update(a)
    return h.hexdigest()


def cases(stage):
    return CASES[:1 if stage == 'cut' else 2 if stage == 'repeat' else 4]


def acquire(stage, i, replay=False):
    bank = None if stage == 'cut' else get('cut', i)
    for k, f in cases(stage):
        if stage == 'cut':
            out = freeze(i, prefix(i))
        elif stage == 'event':
            out = detect(i, k, bank, f)
        elif stage == 'path':
            out = follow(i, k, bank, get('event', i, k, f), f)
        else:
            out = repeat(i, k, get('event', i, k))
        code = digest(out)
        dest = location(stage, i, k, f)
        if replay:
            assert digest(get(stage, i, k, f)) == code, (stage, i, k, f)
        else:
            np.savez(dest, **out)
            dest.with_suffix('.sha').write_text(code+'\n')


def fingerprint(stage, starts, audit=False):
    h = sha256()
    for i in starts:
        for k, f in cases(stage):
            code = location(stage, i, k, f).with_suffix('.sha').read_text().strip()
            if audit:
                assert code == digest(get(stage, i, k, f))
            h.update(code.encode())
    return h.hexdigest()


def block(stage, starts):
    t = time.process_time()
    for pos, i in enumerate(starts, 1):
        acquire(stage, i)
        if pos % 8 == 0 or pos == len(starts):
            print(stage, i, 'count', pos, 'CPU s', round(time.process_time()-t, 3),
                  'peak KiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
    print(stage, 'SHA256', fingerprint(stage, starts), flush=True)


def replay(starts):
    for i in starts:
        for stage in STAGES:
            acquire(stage, i, True)
        print('Exact replay from initialization', i, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=(*STAGES, 'all', 'pilot', 'hash', 'verify', 'replay', 'score'))
    parser.add_argument('lo', nargs='?', type=int, default=0)
    parser.add_argument('hi', nargs='?', type=int, default=COUNT)
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['OPENBLAS_NUM_THREADS'] == '1'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    CACHE.mkdir(exist_ok=True)
    starts = range(args.lo, args.hi)
    step = args.step
    if step == 'pilot':
        starts = range(-1, 0)
    for stage in STAGES:
        if step in (stage, 'all', 'pilot'):
            block(stage, starts)
        if step == 'hash':
            print(stage, 'SHA256', fingerprint(stage, starts, audit=True))
    if step in ('verify', 'all', 'pilot'):
        from verify import check
        check(starts)
    if step in ('replay', 'all'):
        replay([starts[0], starts[len(starts)//2], starts[-1]])
    if step in ('score', 'all'):
        from report import report
        report(starts)
    print('CPU s, peak KiB', round(time.process_time(), 4), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main()
