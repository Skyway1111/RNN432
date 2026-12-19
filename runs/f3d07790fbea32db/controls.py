"""Capacity, sparse calibration and a segregated logit projection comparator."""
import importlib.util
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr, ndtri
from data import CACHE, END, choices, digest, normal, weights
from fit import ARCHIVE, fit, predict
from learn import raw
from stats import header, ratio, row

PRIOR = '62ca015b8768ff65b79cd3f2482498cddc06085c:runs/a180ceb36db0400c/'
M = ('P','T','S')


def panel():
    x = np.vstack([normal(s,65536) for s in (1767000,1767001)])
    with np.load(CACHE/f'test-{END}.npz') as t:
        y, a = t['y'], t['answer']
        p = {k:t[k] for k in ('P','T','S','W','Wide')}
    return x,y,a,p


def report(tag, names, x, y, a, methods, prefix=''):
    res = {}
    for method in methods:
        p = np.stack([predict(tag,name,END,method,x).argmax(1) for name in names])
        res[method] = row(f'{prefix} {tag} {method}', y, a, p, keep=True)
    return res


def curve():
    x,y,a,p = panel()
    for n in (32768,131072):
        d = report(f'n{n}', ARCHIVE, x, y, a, M)
        for k in ('T','S'):
            for key in ('A','R'):
                print('CI',n,k+'-P',key,(d[k][key]-d['P'][key]).show())


def crossed():
    x,y,a,p = panel()
    r = report('main',ARCHIVE,x,y,a,('PT','TP'))
    for k in ('P','T'):
        r[k] = row('cross '+k, y, a, p[k], keep=True)
    for a,b in (('TP','P'),('PT','P'),('T','PT'),('T','TP')):
        for key in ('A','R','Q'):
            print('CI cross',a+'-'+b,key,(r[a][key]-r[b][key]).show())


def sparse_rows(seed, n, supports):
    rng = np.random.default_rng(seed)
    idx = supports[rng.integers(len(supports),size=n)]
    vals = np.abs(rng.standard_normal((n,3)))
    x = np.zeros((n,10))
    np.put_along_axis(x,idx,vals,axis=1)
    # Fresh ordinary lower inputs at the same positive leaders and positions.
    v = ndtri(rng.random(x.shape)*ndtr(vals.min(1,keepdims=True)))
    np.put_along_axis(v,idx,vals,axis=1)
    assert np.array_equal(x.argsort(1)[:,-3:],v.argsort(1)[:,-3:])
    return x, v


def sparse(dev):
    n = 256 if dev else 131072
    seed = 1779970 if dev else 1766000
    supports = np.array(list(combinations(range(10),3)))
    supports = np.random.default_rng(seed).permutation(supports)
    tr,te = supports[:90],supports[90:]
    x = normal(seed+1,n)
    mix = x.copy()
    mix[n//2:] = sparse_rows(seed+2,n//2,tr)[0]
    names = ('s1',) if dev else ARCHIVE
    print('sparse PCG64',seed,'90/30 supports, training iid +1, mixed 50% +2, test sparse +3/+4, iid +5')
    fit('iid',names,END,M,x,seed+1)
    fit('mix',names,END,M,mix,seed+2)
    m = 192 if dev else 32768
    train,low = sparse_rows(seed+3,m,tr)
    new,held = sparse_rows(seed+4,m,te)
    for tag,xx in (('iid',normal(seed+5,m)),('seen-support',train),('new-support',new),('new-lows',held)):
        y = np.stack([choices(weights(name),xx) for name in names])
        a = xx.argsort(1)[:,-2]
        print('sparseTest',tag, 'n',m, 'net-task',np.mean(y==a),'input/label',digest(xx),digest(y))
        vals = [report(t,names,xx,y,a,M,tag) for t in ('iid','mix')]
        for k in M:
            print('CI sparse',tag,k,'mix−iid A',(vals[1][k]['A']-vals[0][k]['A']).show())


def load_projection():
    dst = CACHE/'prior'
    dst.mkdir(exist_ok=True)
    common = Path(os.getenv('RNN432_DB', '.')).parent
    git = ['git', '--git-dir', str(common)] if (common/'objects').is_dir() else ['git']
    for source in ('model.py','pairs.cpp'):
        content = subprocess.check_output([*git,'show',PRIOR+source])
        (dst/source).write_bytes(content)
    spec = importlib.util.spec_from_file_location('prior_interaction',dst/'model.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    return old


def projection(dev):
    # No estimates produced here feed any choice fit.
    old = load_projection()
    k,bits = (9,6) if dev else (49,10)
    names = ('s1',) if dev else ARCHIVE
    if dev:
        x = normal(1779980,2048)
        y = choices(weights('s1'),x)[None]
        a = x.argsort(1)[:,-2]
    else:
        x,y,a,p = panel()
    final = []
    print('Separate logit projection control',PRIOR,'knots',k,'per-scramble',2**bits)
    for j,name in enumerate(names):
        panels = []
        w = weights(name)
        for rep in range(2):
            seed = (1779981 if dev else 1773000)+2*j+rep
            g = old.substitutions(w,old.sobol(10,bits,seed),grid=old.knots(k))
            print('grid',name,seed,'sha16',digest(g))
            panels.append(g)
        pred = []
        for table in (*panels, np.mean(panels,axis=0)):
            z = old.lookup(old.orthogonal(table,10,k),x)[1]
            pred.append(z.argmax(1))
        print('projection',name,'replicate disagreement',np.mean(pred[0]!=pred[1]),
              'single A',np.mean(pred[0]==y[j]),np.mean(pred[1]==y[j]))
        row('projectedG '+name,y[j],a,pred[2])
        final.append(pred[2])
    d = row('projectedG pooled',y,a,np.stack(final),keep=True)
    for key in d:
        print('CI projectedG',key,d[key].show())
    if not dev:
        print('CI P-projectedG A',(ratio(p['P']==y)-d['A']).show())


def lsq(dev):
    # Same pair basis, solved in double by streaming normal equations.
    names = ('s1',) if dev else ARCHIVE
    n, seed = (4096,1779986) if dev else (524288,1762000)
    x = normal(seed,n)
    if dev:
        test = normal(1779987,2048)
        truth = choices(weights('s1'),test)[None]
        a = test.argsort(1)[:,-2]
    else:
        test,truth,a,_ = panel()
    wt = [weights(name) for name in names]
    lhs,rhs = 0.,0.
    for off in range(0,n,4096):
        v = x[off:off+4096]
        f = raw(v,'pair')
        lhs += f.T@f
        targets = []
        for wi,wh,wo in wt:
            h = np.zeros((len(v),16))
            for q in v.T:
                h = np.maximum(0,h@wh.T+q[:,None]*wi)
            z = h@wo.T
            targets.extend((np.eye(10)[z.argmax(1)]-.1, z-z.mean(1,keepdims=True)))
        rhs += f.T@np.hstack(targets)
    beta = np.linalg.solve(lhs+n*1.e-8*np.eye(len(lhs)),rhs)
    out = np.vstack([raw(test[i:i+4096],'pair')@beta for i in range(0,len(test),4096)])
    pred = out.reshape(len(test),len(names),2,10).argmax(3)
    print('lsq dense 290 features seed', seed, 'n',n, 'ridge=1e-8 beta',digest(beta))
    for j,key in enumerate(('winner','logit')):
        row('lsq '+key,truth,a,pred[:,:,j].T)


if __name__=='__main__':
    st = process_time()
    header()
    cmd = sys.argv[1]
    if cmd=='dev':
        for fn in (sparse,projection,lsq):
            fn(True)
    elif cmd=='curve':
        curve()
    elif cmd=='cross':
        crossed()
    elif cmd=='sparse':
        sparse(False)
    elif cmd=='projection':
        projection(False)
        lsq(False)
    else:
        raise ValueError(cmd)
    print('controlCPU', round(process_time()-st,3))
