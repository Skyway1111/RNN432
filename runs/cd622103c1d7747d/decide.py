"""Read the frozen report tables and count common caps for the registered tests."""
import csv
import os
from pathlib import Path

ROOT = Path(os.environ.get('RUN_OUT', Path(__file__).parent / '.cache/study'))
CAPS = [900000 << k for k in range(9)]
SIGMA = ('.002', '.004')


def read(name):
    with (ROOT / f'{name}.tsv').open() as f:
        yield from csv.DictReader(f, delimiter='\t')


def interval(row):
    return '%.4g [%.4g, %.4g]' % tuple(float(row[q]) for q in ('value', 'lo', 'hi'))


def common(table, key, checks):
    return [k for k, cap in enumerate(CAPS)
            if all(float(table[s, key, q, cap]['hi']) < 1 for s in SIGMA for q in checks)]


def main():
    risk = {(r['sigma'], r['estimator'], r['comparison'], int(r['cap'])): r for r in read('risk')}
    joint = {(r['sigma'], r['method'], r['comparison'], int(r['cap'])): r for r in read('joint')}
    print('Common k with upper 95% <1 at both noises. Columns are pointwise then joint where available.')
    for key in ('flow', 'line'):
        for checks in (('dense', 'warm64'), ('dense',), ('warm64',), ('warm32',), ('cold64',),
                       ('cold32',), ('active',), ('active_stop',), ('repriced',), ('collapsed',),
                       ('larger64',), ('larger32',), ('cached64',), ('cached32',), ('simd_emp64',),
                       ('simd_emp32',), ('refined',), ('strata',)):
            if (SIGMA[0], key, checks[0], CAPS[0]) not in risk:
                continue
            pair = common(risk, key, checks)
            simultaneous = (common(joint, key, checks)
                            if (SIGMA[0], key, checks[0], CAPS[0]) in joint else '-')
            print(key, '+'.join(checks), pair, simultaneous)
    for s in SIGMA:
        print(s, 'high flow/dense', interval(risk[s, 'flow', 'dense', CAPS[-1]]),
              'line/flow', interval(risk[s, 'line', 'flow', CAPS[-1]]))
    for key in ('flow', 'line', 'refined'):
        rows = [r for r in read('work') if r['method'] == key]
        print(key, 'original, alternative overruns', *(sum(int(r[q]) for r in rows)
                                                        for q in ('over', 'alt_over')))
    for r in read('rechecks'):
        if r['policy'] == 'T' and r['quantity'] in ('vs_uniform', 'vs_last'):
            print(r['sigma'], 'T coverage', r['quantity'], interval(r))
    for r in read('conditional'):
        if int(r['cap']) == CAPS[-1] and r['method'] == 'line' and r['quantity'] == 'ray_vs_flow':
            print(r['sigma'], 'high', r['grid'], 'ray line/flow', interval(r))


if __name__ == '__main__':
    main()
