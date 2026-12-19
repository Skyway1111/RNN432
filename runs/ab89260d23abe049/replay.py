"""Independent eight-row replay. Use full rows, native integer ratios and no shared suffixes."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from base import NAMES, zoo


def witness(w):
    a, r, o = [np.vectorize(Fraction, otypes=[object])(v) for v in w]
    h = np.zeros((8,16), dtype=object)
    x = [[m,-3,2,-2,0,s,-4,1,u,v] for (m,s),u,v in
         product(((5,4),(4,5)),(-1,6),(3,7))]
    for t in np.transpose(x).tolist():
        h = np.maximum(h @ r.T + np.array(t, dtype=object)[:,None]*a, 0)
    z = h @ (o[0]-o[5])
    return (z[0]-z[1]-z[2]+z[3]-z[4]+z[5]+z[6]-z[7])/2


def draw(seed, n):
    g = np.random.default_rng(seed)
    x = g.standard_normal((n,10-2))
    a,b = np.argsort(-x, axis=1)[:,:2].T
    i = np.arange(n)
    m,s = x[i,a],x[i,b]
    h,l = ndtr(-m),ndtr(s)
    lo = ndtri(g.uniform(size=(n,2)) * l[:,None])
    hi = -ndtri(g.uniform(size=(n,2)) * h[:,None])
    return x,a,b,lo,hi,np.minimum(h,l)**2


def replay(w, q):
    x,a,b,lo,hi,p = q
    i = np.arange(len(x))
    rows = []
    for y,z in product((lo,hi), repeat=2):
        block = np.column_stack([x,y[:,0],z[:,1]])
        flip = block.copy()
        flip[i,a],flip[i,b] = x[i,b], x[i,a]
        h = np.zeros((len(x)*2,16))
        for xx in np.vstack([block,flip]).T:
            h = np.fmax(h @ w.R.T + np.outer(xx,w.a),0.)
        first,second = np.split(h @ w.O.T, 2)
        rows.append(((first[i,a]-second[i,a])-(first[i,b]-second[i,b]))/2)
    return np.column_stack([p, *rows, hi[:,1] > hi[:,0]])


def stats(r):
    z, a,b,c,d,_ = r.T
    p = z / z.sum()
    y = d-c-b+a
    g = b+c-2*a
    ratio = (p@y)/(p@g)
    se = (z*(y-ratio*g)).std(ddof=1)/np.sqrt(len(p))/(z@g/len(p))
    return np.r_[p@r[:,1:5], p@y,p@g,ratio,se,np.sqrt(p@y**2),np.sqrt(p@(d-.5*(b+c))**2)]


def main(smoke=False):
    ref = Path('results/experiments/two_records.txt').read_text().splitlines()
    old = [r.split() for r in ref[9:] if r.split()[1] in ('1048576','-') or
           r.startswith('2 ') and r.split()[1] in ('65536','131072')]
    test = [(f's{r[0]}',int(r[1])) if r[1] != '-' else ('example',None) for r in old]
    print('FP64 two records: F00 F01 F10 F11 D rises ratio SE RMSE_add RMSE_mean ; ratio final high rising/falling')
    for base in (854000,936110):
        panels = [draw(base+j, 64 if smoke else 16384) for j in range(2)]
        for (name,t), recorded in zip(test,old):
            w = zoo(name, t)
            if base == 854000 and (t is None or t == 2**20):
                val = witness(w)
                assert val < 0
                assert abs(float(val)-float(next(v for v in ref[1:7] if v.startswith(name)).split()[-1])) < 5.1e-10
                print('Exact rational witness',name,f'{float(val):.11f}')
            ys = np.concatenate([replay(w,q) for q in panels])
            rr = stats(ys)
            if base == 854000 and not smoke:
                target = np.array(recorded[4:12]+recorded[13:15],float)
                np.testing.assert_allclose(rr,target,rtol=5.1e-6)
            print(base,name,t,' '.join(f'{v:.8f}' for v in rr),
                  *(f'{stats(ys[ys[:,5]==sign])[6]:.7f}' for sign in (1,0)))
    print('Independent eight-sequence check passed', 'smoke' if smoke else 'against displayed precision')


if __name__ == '__main__':
    main('--smoke' in sys.argv)
