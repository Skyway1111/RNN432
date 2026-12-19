"""Recount every registered test from the exported rows using direct paired resampling."""
import csv

import numpy as np


@np.errstate(divide="ignore", invalid="ignore")
def check_tables(folder, results, dev=False):
    def read(table):
        with (folder/f'{table}.tsv').open() as fp:
            yield from csv.DictReader(fp, delimiter='\t')

    def key(row):
        return int(row['seed']), int(row['stream'])

    events = {key(row): row for row in read('events')}
    by = {(*key(row), row['arm']): row for row in read('arms') if row['bits'] == '64'}
    ordered = [(i, k) for i in sorted({i for i, _ in events}) for k in (0, 1)]
    assert len(ordered) == len(events)
    n = len(events)//2
    assert len(by) == 24*sum(int(row['t']) <= 128 for row in events.values())
    idx = np.random.Generator(np.random.PCG64(1978900 if dev else 1966900)).integers(n, size=(20000,n))

    def totals(values):
        z = np.asarray(values, float).reshape(n, 2).sum(1)
        parts = [z[k].sum(1) for k in np.array_split(idx, 100)]
        return np.r_[z.sum(), np.concatenate(parts)]

    def event(field):
        return np.array([float(events[k][field] or 0) for k in ordered])

    def arm(a, field):
        return np.array([float(by.get((*k,a), {}).get(field, '0')) for k in ordered])

    def risk(a):
        out = []
        for k in ordered:
            vals = by.get((*k,a), {}).get('repeatTimes')
            out.append(sum(int(v) < 9 for v in vals.split(','))/8 if vals else 0.)
        return np.array(out)

    def changed(a, h):
        return totals(arm(a, 'change'+str(h)))

    def f(a, h):
        return 2*totals(arm(a, 'matchE'+str(h)))/(changed(a,h)+changed('E',h))

    t = event('t')
    observed = t<=128
    count = totals(observed)
    gaps = [abs(totals(event('risk'+str(h)))-totals(t<=h))/(2*n) for h in [4,16,64,128]]
    values = {'P1-calibration': np.mean(gaps, axis=0),
              'P1-jump-error': totals(event('err'))/totals(event('j2')),
              'P2-h16-E/R': changed('E',16)/changed('R',16),
              'P2-h128-R/E': changed('R',128)/changed('E',128),
              'P2-h128-F/E': changed('F',128)/changed('E',128),
              'P3-h8-H-L': (totals(arm('H','next')<=8)-totals(arm('L','next')<=8))/count,
              'P3-h64-H/L': changed('H',64)/changed('L',64),
              'P3-h16-I/d': changed('I',16)/changed('d',16),
              'P4-h4-I': f('I',4),
              'P4-h4-I-S': f('I',4)-f('S',4),
              'P4-h4-h128-I': f('I',4)-f('I',128),
              'P4-h4-forecast': 2*totals(event('response4_hitI'))/(totals(event('response4_change'))+changed('I',4)),
              'P5-new-HL': (totals(risk('H'))-totals(risk('L')))/count,
              'P5-new-hl': (totals(risk('h'))-totals(risk('l')))/count,
              'P6-h128-B': f('B',128)}
    half = (arm('h','nextRisk8')-arm('l','nextRisk8'))/2
    values['P5-new-Brier-hl'] = totals(half*(half-risk('h')+risk('l')))/count
    for a in 'CGKWD':
        values['P6-h128-B-'+a] = f('B',128)-f(a,128)
    assert set(values)==set(results)
    for name, data in values.items():
        data = np.where(np.isfinite(data), data, np.nan)
        status, est, low, high, lo, hi = results[name]
        left, right = np.percentile(data[1:], [2.5, 97.5])
        np.testing.assert_allclose([data[0], left, right], [est, low, high], rtol=1e-10, atol=1e-13)
        expected = 'INC' if not np.isfinite(data).all() else 'PASS' if lo < left and right < hi else 'MISS'
        assert expected == status, name
    print('Independent raw-table recount via direct indexing reproduced points, endpoints and statuses for', len(values), 'checks.')
