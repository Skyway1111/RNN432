"""Recover original forecast and result hashes in the acquisition order of each experiment."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'conductor'


def record(phase, study, files, arrays=False):
    h = sha256()
    for filename in files:
        path = root / study / filename
        if arrays:
            digest = sha256()
            with np.load(path) as data:
                for key in sorted(data):
                    digest.update(key.encode())
                    digest.update(np.ascontiguousarray(data[key]).tobytes())
            h.update(digest.hexdigest().encode())
        else:
            h.update(path.read_bytes())
    print(study, phase, h.hexdigest(), len(files), sep='\t')


for tag, phase in (('pre', 'forecast'), ('post', 'outcome')):
    record(phase, 'permute', [f'cases/{i}_{j}_{tag}.npz' for i in range(96) for j in range(3)], True)
    record(phase, 'flux', [f'results/{tag}-{i}-{j}.npz' for i in range(128) for j in range(3)], True)
    record(phase, 'overlap', [f'trial/{tag}-{i}-{j}.npz' for i in range(3300000,3300256) for j in range(2)], True)
for tag, phase in (('f', 'forecast'), ('o', 'outcome')):
    record(phase, 'credit', [f'test/{tag}_{s}_{a}.npz' for s in range(3460000,3460096)
                             for a in (1024,4096,8192)])
    record(phase, 'retained', [f'test/{tag}_{d}_{n}_{s}.npz' for s in range(3450000,3450096)
                               for d,n in ((2,2),(4,3),(16,3),(4,10),(16,10))])
    record(phase, 'steer', [f'follow-test/{tag}{s}.npz' for s in range(2304012,2304096)])
record('forecast', 'matched', [f'held/p{i}.npz' for i in range(48,192)])
record('forecast', 'contrast', [f'f{i}.npz' for i in range(192)])
record('forecast', 'edge', ['new/lock.npz'])
record('forecast', 'long', ['held/forecast.npz'])
record('forecast', 'slow-memory', [f'test/i{s}.npz' for s in range(3340000,3340160)]+['test/forecast.npz'])
record('outcome', 'slow-memory', sorted((root/'slow-memory/test').resolve().glob('o*.npz')))

# These studies sealed each array across starts, in ascending order.
def stacked(study, tag, paths):
    digests = {}
    for f in paths:
        with np.load(f) as raw:
            for key, v in raw.items():
                digests.setdefault(key, sha256()).update(v.tobytes())
    for key, digest in digests.items():
        print(study, tag + '.' + key, digest.hexdigest(), len(paths), sep='\t')


timing = root / 'rhythm'
stacked('rhythm', 'predict', [timing / f'predict_{s}.npz' for s in range(866000, 866048, 4)])
stacked('rhythm', 'weights', [timing / f'weights_{s}.npz' for s in range(866000, 866048)])
for tag in ('init', 'body', 'edit', 'train', 'eval'):
    stacked('rotate', tag, [timing / 'rotate' / f'{tag}-{s}.npz' for s in range(868000, 868064)])
