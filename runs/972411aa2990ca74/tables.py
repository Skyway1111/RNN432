"""Event-level records, one row per start and stream (including censored observations)."""
import csv

import numpy as np

from core import BATCH, D, DIM, EDGES, N, ROOT, STOP, TIMES, seed
from events import ARMS, HORIZONS, INJECT, SINGLE
from follow import ALT, MEASURES
from run import get


def observation(i, stream, cut):
    e, f = (get('event', i, stream, p) for p in (False, True))
    z, v = (get('path', i, stream, p) for p in (False, True))
    s = cut['s']
    prob = cut['risk'][-1]
    isotropic = BATCH*np.linalg.norm(cut['c'], axis=1).sum()*np.sqrt(2/(np.pi*DIM))
    row = dict(seed=seed(i, 0), stream=stream, t=e['t'], t32=f['t'], ties=e['ties'],
               risk=cut['risk'][TIMES-1], size=cut['size'].cumsum()[TIMES-1],
               iso=isotropic, peak=cut['peak'], law=cut['site']/prob, power=cut['power']/prob,
               bins=cut['mark']/prob, fixed=z['fixed_choices'].sum(-1), fixed32=v['fixed_choices'].sum(-1))
    if f['t'] <= STOP:
        row.update(where32=f['flips'][0], multiple32=len(f['flips']), shock32=np.linalg.norm(s*f['j']),
                   counts32=v['count'], choice32=v['event_choices'].sum(-1), active32=v['active'])
    if e['t'] > STOP:
        return row
    j, jhat = e['j']*s, e['jhat']*s
    gate = e['flips'][0]
    token, _, unit = gate
    local = np.r_[unit, D+D*unit+np.arange(D)]
    first = np.sum(j**2)
    inj = e['inj']
    repeat = get('repeat', i, stream)['second']
    norm = np.linalg.norm(inj*s, axis=1)
    cos = (inj*s) @ j/np.maximum(norm*np.sqrt(first), 1.e-80)
    row.update(where=gate, multiple=len(e['flips']), j2=first, jp=jhat @ jhat,
               err=np.sum((j-jhat)**2), error_direct=np.sum((j-e['direct']*s)**2),
               errbit=np.sum((j-(e['bit']-e['grad'][0])*s)**2),
               local2=np.sum(j[local]**2), bindex=np.searchsorted(EDGES, np.sqrt(first)),
               altloc=e['loc'], pairinfo=e['pair'], risk2=e['prisk'], initial=e['immediate'],
               norm=norm, cosine=cos, raw=np.linalg.norm(inj, axis=1),
               counts=z['count'], againstE=z['versus'], own=z['own'], active=z['active'],
               leave=z['leave'], energy=z['energy'], output=z['he'], shock=z['shock'],
               choice=z['event_choices'].sum(-1), individual=z['event_choices'],
               predicted=z['predicted'].sum(-1), fit=z['fit'], delay=z['delay'].sum(-1),
               repeat=repeat)
    return row


def collate(starts):
    records = []
    for i in starts:
        cut = get('cut', i)
        for stream in range(2):
            records.append(observation(i, stream, cut))
    # Missing post-event values are placeholders with zero weight. Fixed-time
    # outcomes are always measured, including when there was no event.
    sample = {key: v for row in records for key, v in row.items()}
    return {k: np.stack([r.get(k, np.zeros_like(v)) for r in records]) for k, v in sample.items()}


def lineout(path, rows):
    with path.open('w', newline='') as fp:
        head = None
        for row in rows:
            if head is None:
                head = tuple(row)
                write = csv.writer(fp, delimiter='\t', lineterminator='\n').writerow
                write(head)
            assert tuple(row) == head
            write([str(x) if x is not None else '' for x in row.values()])


def events(d):
    for i, t in enumerate(d['t']):
        base = {key: d[key][i] for key in ('seed', 'stream', 't', 't32', 'ties', 'peak')}
        base.update({f'risk{h}': d['risk'][i, j] for j, h in enumerate(TIMES)})
        observed = t <= STOP
        fp = d['t32'][i] <= STOP
        for key, yes in (('where', observed), ('where32', fp)):
            for name, val in zip(('token', 'row', 'unit'), d[key][i]):
                base[key+'_'+name] = val if yes else None
        for k in ('multiple', 'j2', 'jp', 'err', 'error_direct', 'errbit', 'local2', 'bindex'):
            base[k] = d[k][i] if observed else None
        for k in ('multiple32', 'shock32'):
            base[k] = d[k][i] if fp else None
        for j, a in enumerate('AERF'):
            for k in ('fixed', 'fixed32'):
                base[k+a] = d[k][i, j, 1]
        for j, name in enumerate(('response', 'inertia', 'direct', 'sham')):
            for k, age in enumerate((4, 16)):
                for num, field in ((1, 'change'), (6, 'hitI')):
                    base[f'{name}{age}_{field}'] = d['predicted'][i, k, j, num] if observed else None
        for j, name in enumerate(('otherUnit', 'otherToken', 'otherRow', 'hiRow', 'hiUnit', 'loRow', 'loUnit')):
            base[name] = d['altloc'][i, j] if observed else None
        for j, name in enumerate(('High', 'Low')):
            base[name+'dist'] = d['pairinfo'][i, 10+j] if observed else None
        yield base


def arms(d):
    for i, t in enumerate(d['t']):
        for f, names in ((False, ARMS), (True, SINGLE)):
            if (d['t32'][i] if f else t) > STOP:
                continue
            values = d['choice32' if f else 'choice'][i]
            counts = d['counts32' if f else 'counts'][i]
            for j, a in enumerate(names):
                count = counts[:, j]
                row = dict(seed=d['seed'][i], stream=d['stream'][i], bits=32 if f else 64, arm=a,
                           next=np.argmax(count>0)+1 if count.any() else STOP+1, switches=count.sum())
                for k, h in enumerate(TIMES):
                    for p, value in enumerate(values[k, j]):
                        if p != 10:
                            row[f'{MEASURES[p]}{h}'] = value
                pulse = not f and a in INJECT
                for name in ('raw', 'norm', 'cosine'):
                    row[name] = d[name][i, INJECT.index(a)] if pulse else None
                for p, name in enumerate(('stepScaled', 'stepRaw', 'stepH2')):
                    row[name] = d['shock'][i, j, p] if not f else None
                for k, h in enumerate(HORIZONS):
                    row[f'nextRisk{h}'] = d['risk2'][i, k, INJECT.index(a)] if pulse else None
                row['repeatTimes'] = (','.join(map(str, d['repeat'][i, :, ALT.index(a)]))
                                      if not f and a in ALT else None)
                row['vsEswitches'] = d['againstE'][i, :, j].sum() if not f else None
                yield row


def export(d, folder=ROOT):
    lineout(folder/'events.tsv', events(d))
    lineout(folder/'arms.tsv', arms(d))
