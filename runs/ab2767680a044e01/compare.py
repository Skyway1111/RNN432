"""Descriptive check of which answers the controls change, after seeing aggregate rates."""
import time

import numpy as np
import torch

from az.response import scale
from experiment import COUNT, digest, fetch
from measure import changes, choice, vector
from modes import AGE, ARMS, TIMES
from report import bootstrap, row, transition

CONTROLS = {'cutF': ('Z', 'uniformF', 'condF', 'haarF', 'diagF', 'scrambleF', 'stepF', 'energyF', 'cutS'),
            'cutS': ('Z', 'condS', 'haarS', 'stepF', 'energyF', 'cutF')}


def controls(i):
    trial = fetch('train', i)
    bank = fetch('freeze', i)
    s = scale(bank['state'][2], AGE)
    du = dict(zip(ARMS, (bank['state'][1]-bank['moments'])*s))
    result = {}
    for t in (4, 64):
        j = TIMES.index(t)
        arm = dict(zip(ARMS, trial['actual'][j]))
        answers = {key: choice(arm[key]) for key in sorted({'N'}.union(*CONTROLS.values()))}
        n, _, f, g = map(choice, trial['repeat'][j])
        result[f'repeat {t}'] = np.array([(f != n).mean(), (g != n).mean()])
        for target, comps in CONTROLS.items():
            d = (arm['N']-arm[target])/s
            for alt in comps:
                x = (arm['N']-arm[alt])/s
                stats = changes(answers['N'], answers[target], answers[alt])
                result[f'{t} {target} {alt}'] = np.array([*vector(du[alt], du[target])[1:4],
                                                           *vector(x, d)[1:4], *stats])
    return result


def report():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    records = [controls(i) for i in range(COUNT)]
    data = {k: np.stack([r[k] for r in records]) for k in records[0]}
    print('\nDescriptive check after aggregate results. SHA256', digest(data))
    print('Alternative edits vs true cut. Initial removed u cosine, final effect cosine and RMS ratio '
          'in Adam distance, true and control disagreement, exact cut-answer recall precision F1, wrong-new recall.')
    b = bootstrap(COUNT)
    for tag, v in data.items():
        if tag.startswith('repeat'):
            f, s = (b @ v).T
            row(tag+' F S F/S disagreement', f, s, f/s)
        else:
            x, y, z, a, c, d = (b @ v[:, :6]).T
            row(tag, z/np.sqrt(x*y), d/np.sqrt(a*c), np.sqrt(a/c), *transition((b @ v[:, 6:]).T)[:6])
    print('CPU seconds', time.process_time())


if __name__ == '__main__':
    report()
