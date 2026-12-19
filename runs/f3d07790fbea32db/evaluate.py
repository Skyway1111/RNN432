"""Apply frozen student coefficients on paired inputs. Hold-out truth is opened last."""
import sys
from time import process_time
import numpy as np

from data import CACHE, END, choices, digest, normal, weights
from fit import ARCHIVE, EARLY, FINAL, FRESH, TIMES, predict
from stats import counts, header, row, cluster


def panel(x, tag, names, step, methods, donor=True, include_teacher=True):
    ps = {}
    for method in methods:
        ps[method] = np.stack([predict(tag, name, step, method, x).argmax(-1).astype(np.int8)
                               for name in names])
        print('prediction', tag, step, method, digest(ps[method]), flush=True)
    if donor:
        for method, choice in (('donor', predict(tag, 's0', step, 'P', x).argmax(-1)),
                               ('otherNet', choices(weights('s0', step), x))):
            ps[method] = np.broadcast_to(choice.astype(np.int8), (len(names),len(x)))
            print('prediction', tag, step, method, digest(ps[method]), flush=True)
    ans = x.argsort(1)[:, -2].astype(np.int8)
    ps['sort'] = np.broadcast_to(ans, (len(names),len(x)))
    if not include_teacher:
        return ps
    y = np.stack([choices(weights(name, step), x) for name in names]).astype(np.int8)
    print('teacher answers', step, digest(y), 'input sha16',digest(x),flush=True)
    return y, ans, ps


def fixed(names, step, y, ans, ps, tag='', compare=True):
    for i, name in enumerate(names):
        for method, p in ps.items():
            label = f'{tag} {name} {step} {method}'
            row(label, y[i], ans, p[i])
            if method in ('P','T','S','W','Wide'):
                counts(label, y[i], ans, p[i])
    stats = {}
    for method, p in ps.items():
        label = f'{tag} pooled {step} {method}'
        r = stats[method] = row(label, y, ans, p, keep=True)
        counts(label, y, ans, p)
        for key in r:
            print('CI', label, key, r[key].show())
    if compare:
        for a, b in (('P','sort'),('P','U'),('P','A'),('P','V'),('P','B'),('P','donor'),
                     ('P','Z'),('T','P'),('T','Wide'),('S','P'),('S','W'),('S','T'),
                     ('W','T'),('S','Wide'),('Wide','P'),('T','PT'),('T','TP'),('PT','P'),('TP','P')):
            if a in stats and b in stats:
                for key in ('A','R','Q','F1'):
                    if b=='sort' and key=='Q':
                        continue
                    print('CI', tag, step, a+'-'+b, key, (stats[a][key]-stats[b][key]).show())


def starts(names, step, y, ans, ps, draws):
    rates = {}
    for method, p in ps.items():
        v = []
        for i, name in enumerate(names):
            label = f'{name} {step} {method}'
            r = row(label, y[i], ans, p[i], keep=True)
            v.append([r[k].v for k in ('A','R','Q','F1')])
            if method in ('P', 'T', 'S'):
                counts(label, y[i], ans, p[i])
        rates[method] = np.array(v)
        row(f'pool {step} {method}', y, ans, p)
    for a, b in (('T','P'), ('S','P'), ('S','T'), ('P','sort'), ('P','A'), ('P','donor'), ('P','otherNet')):
        rates[a+'-'+b] = rates[a]-rates[b]
    for label, arr in rates.items():
        for j, key in enumerate(('A','R','Q','F1')):
            if 'sort' in label and key=='Q':
                continue
            cluster(f'{step} {label} {key}', arr[:, j], draws)
    return rates


def run(stage):
    header()
    if stage == 'dev':
        x = normal(1779946, 2048)
        names, step = ('s1',), 16384
        y, a, p = panel(x,'dev',names,step,EARLY+('U','V','W','Wide'))
        fixed(names, step, y, a, p, 'dev')
        return
    if stage == 'fresh':
        units = FRESH
        seeds, n = (1767010,1767011), 32768
        print('cluster cols mean t95lo t95hi bootstraplo hi min max draws=20000 PCG64=1770001')
        draws = np.random.default_rng(1770001).integers(len(units),size=(20000,len(units)))
        x = np.vstack([normal(s,n) for s in seeds])
        print('fresh Gaussian PCG64', seeds, 'n/panel',n,'shared all starts and stops')
        out = {}
        for step in TIMES:
            y, ans, ps = panel(x, 'main', units, step, EARLY)
            np.savez(CACHE/f'test-{step}.npz', y=y, answer=ans, **ps)
            out[step] = starts(units, step, y, ans, ps, draws)
        for k in ('P','T','S','A','T-P','S-P','P-donor'):
            for a,b in ((1024,16384), (65536,16384), (16384,1024)):
                cluster(f'{a} minus {b} {k} A',out[a][k][:,0]-out[b][k][:,0],draws)
        return
    assert stage=='archive'
    seeds, n = (1767000,1767001), 65536
    x = np.vstack([normal(s,n) for s in seeds])
    print('archive Gaussian PCG64',seeds,'n/panel',n,'shared four teachers')
    y, ans, ps = panel(x,'main',ARCHIVE,END,FINAL)
    np.savez(CACHE/f'test-{END}.npz', y=y, answer=ans, **ps)
    fixed(ARCHIVE,END,y,ans,ps,'archive')
    for i,seed in enumerate(seeds):
        r = slice(i*n,(i+1)*n)
        for method in ('sort','P','T','S','W','Wide'):
            row(f'panel {seed} {method}',y[:,r],ans[r],ps[method][:,r])


if __name__=='__main__':
    start = process_time()
    run(sys.argv[1])
    print('evalCPU', round(process_time()-start,3))
