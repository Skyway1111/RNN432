"""Freeze all scores using calibration answers. No test decisions or teacher margins."""
import sys
from time import process_time
import numpy as np

from data import CACHE, END, choices, digest, normal, weights
from learn import scores
from student import Design

ARCHIVE = ('s2', 's3', 's4', 'example')
FRESH = tuple(f'f{i}' for i in range(16))
TIMES = (1024, 16384, 65536)
FINAL = ('P', 'T', 'S', 'W', 'Wide', 'A', 'U', 'V', 'B', 'Z')
EARLY = ('P', 'T', 'S', 'A')
# calibration count, scale of exact pairwise score, optimization steps
RECIPE = {1024:(65536, 0, 46), 16384:(131072, 3, 55), 65536:(131072, 10, 55),
          END:(524288, 40, 60)}


def path(tag, name, step, method):
    return CACHE/f'{tag}-{name}-{step}-{method}.npz'


def read(tag, name, step, method):
    with np.load(path(tag, name, step, method)) as p:
        return float(p['scale']), p['coef']


def predict(tag, name, step, method, x, replace=None):
    scale, coef = read(tag, name, step, method)
    return scores(x, replace or method, scale, coef)


def fit(tag, names, step, methods, x, seed, donor=False):
    _, scale, steps = RECIPE[step]
    start = process_time()
    ys = {}
    for name in (*names, *(('s0',) if donor else ())):
        w = weights(name, step)
        y = ys[name] = choices(w, x)
        print('cal', tag, name, step, seed, len(x), 'sha16 weights/inputs/labels',
              digest(*w), digest(x), digest(y), flush=True)
    print('calCPU', round(process_time()-start, 3), flush=True)
    for method in methods:
        st = process_time()
        s = 0 if method in ('A', 'Z') else scale
        cap = 0 if method=='A' or step==1024 else 2
        design = Design(x, method, s)
        print('design', tag, step, method, 'coef', design.width, 'prior', s, 'cap', cap,
              'nnz8/row', round(len(design.cells)/len(x), 4), 'cpu', round(process_time()-st, 3), flush=True)
        for name, y in ys.items():
            if name == 's0' and donor and method != 'P':
                continue
            st = process_time()
            w, (it, fc, loss, grad) = design.fit(y, steps, 2e-6, cap)
            np.savez(path(tag, name, step, method), scale=s, coef=w)
            print('fit', tag, name, step, method, 'iter/eval/loss/maxgrad', it, fc, f'{loss:.7f}',
                  f'{grad:.6g}', 'sha16', digest(w), 'cpu', round(process_time()-st, 3), flush=True)
        del design
    print('fitCPU', tag, step, round(process_time()-start, 3), flush=True)


def run(stage):
    if stage == 'dev':
        fit('dev', ('s1',), 16384, EARLY+('U', 'V', 'W', 'Wide'), normal(1779945, 2048), 1779945, True)
    elif stage == 'archive':
        fit('main', ARCHIVE, END, FINAL, normal(1762000, RECIPE[END][0]), 1762000, True)
    elif stage == 'fresh':
        for t in TIMES:
            fit('main', FRESH, t, EARLY, normal(1762001, RECIPE[t][0]), 1762001, True)
    elif stage == 'cross':
        fit('main', ARCHIVE, END, ('PT', 'TP'), normal(1762000, RECIPE[END][0]), 1762000)
    elif stage == 'size':
        for n in (32768, 131072):
            fit(f'n{n}', ARCHIVE, END, ('P', 'T', 'S'), normal(1762000, n), 1762000)
    else:
        raise ValueError(stage)


if __name__=='__main__':
    run(sys.argv[1])
