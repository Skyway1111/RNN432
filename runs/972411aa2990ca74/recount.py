"""Independent paired P7 recount from plain exported data."""
from pathlib import Path
import argparse
import csv

import numpy as np


def recount(folder, log, seed):
    with (folder/'online.tsv').open() as fp:
        records = list(csv.DictReader(fp, delimiter='\t'))
    n = len(records)//2
    pairs = [(int(r['seed']), int(r['stream'])) for r in records]
    assert pairs == [(s,k) for s in sorted(set(i for i, _ in pairs)) for k in range(2)]
    with (folder/'events.tsv').open() as fp:
        events = list(csv.DictReader(fp, delimiter='\t'))
    for e, r in zip(events, records, strict=True):
        assert (r['seed'], r['stream'], r['actual']) == (e['seed'], e['stream'], e['t'])
        assert all(r[a+'Change'] == e['fixed'+a] for a in 'AER')
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(0, n, size=(20000,n))
    def intervals():
        for line in log.read_text().splitlines():
            if line.startswith('CHECK P7-'):
                _, label, status, *values = line.split()
                yield label, (status, *map(float, values))
    expected = dict(intervals())

    def total(f):
        vals = np.array([int(f(r)) for r in records]).reshape(n,2).sum(1)
        return np.r_[vals.sum(), np.concatenate([vals[j].sum(1) for j in np.array_split(draws, 80)])]

    elig = total(lambda r: int(r['actual'])<=128)
    recall, f1 = {}, {}
    for a in ('tangent', 'meanH', 'moment'):
        def hit(r):
            return int(r['actual'])<=128 and r[a+'T']==r['actual'] and r[a+'Site']==r['actualSite']
        correct = total(hit)
        recall[a] = correct/elig
        f1[a] = 2*total(lambda r: r[a+'MatchE'])/(total(lambda r: r[a+'Change'])+total(lambda r: r['EChange']))
    observed = {'P7-event-recall': recall['tangent'], 'P7-choice-F1': f1['tangent']}
    for a in ('meanH','moment'):
        observed['P7-recall-vs-'+a] = recall['tangent']-recall[a]
        observed['P7-F1-vs-'+a] = f1['tangent']-f1[a]
    assert observed.keys()==expected.keys()
    for label, values in observed.items():
        status, point, left, right, lower, upper = expected[label]
        lo, hi = np.quantile(values[1:], [.025,.975])
        np.testing.assert_allclose([values[0], lo, hi], [point, left, right], atol=1e-12, rtol=1e-12)
        assert status == ('PASS' if lower<lo and hi<upper else 'MISS')
    print('Clean online recount: all', len(records), 'case keys and clock outcomes; 6/6 independent estimates, intervals and statuses.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('--dev', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    recount(root/'.cache' if args.dev else root, args.result, 1978900 if args.dev else 1966900)
