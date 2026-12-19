"""Initial signed force power, sign predictions, controls and uncertainty."""
import sys
from pathlib import Path

import numpy as np

from core import CELLS, keys, setup, split
from report import bootstrap


def forces(g,p):
    de,te,dh,th,model,o,lin = g.transpose(2,0,1,3)
    if p in 'HML':
        return dict(H=dh,M=.375*dh,L=dh-lin)[p], (.5 if p=='M' else 1)*th, model
    d = de if p in 'EAK' else (o if p=='O' else np.zeros_like(o))
    return d,te,np.zeros_like(model) if p in 'AX' else model


def cross(a,b):
    return ((a[:,0]*b[:,1]+a[:,1]*b[:,0])*.5).sum(-1)


def scale(a,b):
    x,y = a.mean(),b.mean()
    if x<0 or y<=0:
        return 'undefined'
    w = bootstrap(len(a))
    valid = ((w@a)>=0)&((w@b)>0)
    if valid.mean() < .975:
        return f'{np.sqrt(x/y):.5f} [unstable {valid.mean():.3f}]'
    lo,hi = np.quantile(np.sqrt((w[valid]@a)/(w[valid]@b)),[.025,.975])
    return f'{np.sqrt(x/y):.5f} [{lo:.5f},{hi:.5f}]'


def power(d,n,g):
    values = {}
    for p in ('HEMLO' if n==10 else 'EO'):
        D,T,P = forces(g,p)
        for name,sl in split(d,n).items():
            gd,gt,gp = [q[:,:,sl] for q in (D,T,P)]
            gc = gd-gp
            v = np.stack([cross(a,a) for a in (gd,gt,gp,gc)]+
                         [cross(gd,gp),cross(gt,gc),
                          .5*((gt[:,0]-gt[:,1])**2).sum(1)],axis=1)
            values[p,name] = v
            if name=='all' or p in 'HE':
                u = ' '.join(f'{q: .6g}' for q in v.mean(0))
                print(f'{d:2} {n:2} {p} {name:>3} {u}   {scale(v[:,1],v[:,3])}')
    return values


def bal(y,h,weight):
    """Balanced accuracy on pooled edges. h gives the probability of calling an opposite sign."""
    tp = weight@np.mean(y*h,axis=1)
    tn = weight@np.mean((1-y)*(1-h),axis=1)
    diff = weight@y.mean(1)
    return (tp/diff+tn/(1-diff))/2


def rates(y,h):
    p = y.mean()
    if p in (0,1):
        return 'empty'
    f = h.mean()
    ba = .5*((y*h).mean()/p+((1-y)*(1-h)).mean()/(1-p))
    return f'{f:.4f}/{ba:.4f}'


def displacement(datasets):
    print('\nOrdinary start checks. t512 all edges, same prefix of readout rows and last three rows.')
    print('Sign, weighted by mean absolute change, other-start sign, RMS Y, RMS Z, RMS half contrast, contrast/common RMS')
    for d in (4,16):
        small = datasets[d,3][1][:,0]
        large = datasets[d,10][1][:,0]
        np.testing.assert_array_equal(small,large[:,:small.shape[1]])
        print('identical Wi, Wh and first three Wo rows across lengths',d,len(small))
        for n in (3,10):
            w = datasets[d,n][1]
            ii = keys(n)
            for p in ('HABXOU' if n==3 else 'HEABXOUKML'):
                a,b = [w[:,ii.index((p+q,512))]-w[:,0] for q in 'YZ']
                parts = split(d,n)
                if n==10:
                    parts.update(prefix=slice(-d*n,-d*(n-3)),suffix=slice(-d*3,None))
                for part,sl in parts.items():
                    x,z = a[:,sl],b[:,sl]
                    signs = .5*(1+np.sign(x)*np.sign(z))
                    weights = np.abs(x)+np.abs(z)
                    weighted = np.sum(weights*signs)/weights.sum() if weights.sum() else np.nan
                    leave = (np.sign(z).sum(0)-np.sign(z))/(len(w)-1)
                    other = .5*(1+np.mean(np.sign(x)*leave))
                    rms = lambda v: np.sqrt(np.mean(v*v))
                    ratio = rms(x-z)/rms(x+z) if rms(x+z) else np.nan
                    out = (signs.mean(),weighted,other,rms(x),rms(z),rms((x-z)*.5),ratio)
                    print(f'{d:2} {n:2} {p} {part:>6}', ' '.join(f'{v:.6g}' for v in out))


def evaluate(root):
    print('Ordinary initial weights. Mean independent-panel cross-products in unnormalized parameter units.')
    print('d n pair block DD TT PP CC DP TC Tnoise and RMS T/C [95%]. C=D-P. Tnoise estimates noise power of a single panel.')
    boxes = {}
    datasets = {}
    for d,n in CELLS:
        with np.load(root/f'weights{d}_{n}.npz') as z:
            w = z['w'].astype(float)
        with np.load(root/f'force{d}_{n}.npz') as z:
            g = z['g'][:len(w)]
            np.testing.assert_array_equal(w[:,0], z['w0'][:len(w)])
        boxes[d,n] = power(d,n,g)
        datasets[d,n] = (g,w)

    def pool(n,p,part='all'):
        return (boxes[4,n][p,part]+boxes[16,n][p,part])/2

    print('\nPooled RMS field ratios. Point thresholds, pooled squared norms then square-root.')
    for n in (3,10):
        for p in ('E' if n==3 else 'EH'):
            v = pool(n,p)
            print(n,p,'T/C',scale(v[:,1],v[:,3]),'T/D',scale(v[:,1],v[:,0]),'P/D',scale(v[:,2],v[:,0]))
    va,vb = pool(3,'E'),pool(10,'E')
    r3,r10 = [np.sqrt(x[:,1].mean()/x[:,3].mean()) for x in (va,vb)]
    boot = bootstrap(len(va))
    ra,rb = [np.sqrt((boot@x[:,1])/(boot@x[:,3])) for x in (va,vb)]
    print('E n3>.4',r3,r3>.4,'n10<.25',r10,r10<.25,'relative>3',r3/r10,np.quantile(ra/rb,[.025,.975]),r3>3*r10)

    print('\nForecast a divergent weight by |T|>|C|. Actual movement from initialization, zeros half.')
    print('Reports actual divergence then call rate/balanced accuracy. LOO calls a divergence when other seeds do on >half.')
    print('d n pair  step part actual full noP noD always-same LOO. Pooled edges with each model equally many.')
    pooled = {}
    for (d,n),(g,w) in datasets.items():
        ii = {k:j for j,k in enumerate(keys(n))}
        for p in ('HEABXOULMK' if n==10 else 'HABXOU'):
            D,T,P = [v.mean(1) for v in forces(g,p)]
            for t in (128,512):
                i = w[:,0]
                a,b = [w[:,ii[p+q,t]]-i for q in 'YZ']
                y = .5*(1-np.sign(a)*np.sign(b))
                loo = (y.sum(0)-y)/(len(y)-1)
                predictions = [(np.abs(T)>np.abs(c)).astype(float) for c in (D-P,D,P)]
                predictions += [np.zeros_like(y),(loo>.5).astype(float)]
                pooled[d,n,p,t] = y,predictions
                for part,sl in split(d,n).items():
                    if p not in 'HE' and part!='all':
                        continue
                    print(f'{d:2} {n:2} {p:2} {t:4} {part:>3} {y[:,sl].mean():.4f}',
                          ' '.join(rates(y[:,sl],h[:,sl]) for h in predictions))
    print('\nEqual-weight average of width-specific pooled-edge BA at n3. Intervals resample paired starts.')
    for t,limit in [(128,.65),(512,.55)]:
        values = []
        for d in (4,16):
            y,hs = pooled[d,3,'H',t]
            weights = np.vstack([np.full((1,len(y)),1/len(y)),bootstrap(len(y))])
            values.append(np.stack([bal(y,h,weights) for h in hs]))
        avg = np.mean(values,0)
        print('t',t,'full',avg[0,0],np.quantile(avg[0,1:],[.025,.975]),'threshold',limit,avg[0,0]>limit)
        for j,name in enumerate(('noP','noD','always-same','LOO'),1):
            diff = avg[0]-avg[j]
            print('full minus',name,diff[0],np.quantile(diff[1:],[.025,.975]))
    displacement(datasets)


if __name__ == '__main__':
    setup()
    evaluate(Path(sys.argv[1]))
