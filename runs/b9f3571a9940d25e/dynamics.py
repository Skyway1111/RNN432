"""Exploratory two-endpoint gradient decomposition on paired training trajectories."""
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import softmax
from az.field import unpack
from az.zoo import flat, initialize

from core import CELLS, keys, setup, split
from force import back, forward, gradient, orbit
from report import bootstrap


def estimates(left, right, design, mode, verify=False):
    x, q = design
    g = [0.,0.]
    skl = 0.
    for sign in (1,-1):
        label = 1 if mode=='E' else 1+sign
        for j in range(0,len(x),1024):
            sl = slice(j,j+1024)
            u = sign*x[sl]
            a,za = forward(left,u)
            b,zb = forward(right,u)
            pa,pb = [softmax(z,axis=1) for z in (za,zb)]
            mid = (pa+pb)*.5-1/x.shape[1]
            delta = (pa-pb)*.5
            skl += .5*np.sum(delta*(za-zb))
            roots = np.concatenate([label*q[:2,sl], mid[None], delta[None]])
            for side,h,w in ((0,a,left),(1,b,right)):
                result = back(w,u,h,roots)
                g[side] += result
                if verify:
                    s = 1-2*side
                    one = label*(q[0,sl]+s*q[1,sl])
                    ref = gradient(w,u,one[None])
                    got = result[0]+s*result[1]-result[2]-s*result[3]
                    np.testing.assert_allclose(ref[0]-ref[1],got,rtol=2e-12,atol=2e-12)
    den = 2*len(x)
    return np.stack(g)/den,skl/den


def diagnostics(d,n,weights,designs,mode,verify):
    y,z = [unpack(w,d,n) for w in weights]
    dw = (weights[0]-weights[1])*.5
    records = [estimates(y,z,panel,mode,verify) for panel in designs]
    a,b = np.stack([q for q,_ in records]).transpose(1,2,0,3)
    direct = (a[1]+b[1])*.5
    jac = (a[0]-b[0])*.5
    gate = (b[2]-a[2])*.5
    prob = -(a[3]+b[3])*.5
    model = gate+prob
    total = direct+jac+model
    common = (a[0]+b[0]+a[1]-b[1]-a[2]-b[2]-a[3]+b[3])*.5
    np.testing.assert_allclose(total+common, a[0]+a[1]-a[2]-a[3],atol=1e-15)
    result = {}
    for part,sl in split(d,n).items():
        def dot(u,v):
            return .5*(u[0,sl]@v[1,sl]+u[1,sl]@v[0,sl])
        refs = [direct,jac,model,gate,prob,total]
        result[part] = np.array([*(dot(direct,v) for v in refs),dot(total,total),dot(common,common),
                                 *(dw[sl]@v[:,sl].mean(0) for v in refs),
                                 np.mean([val for _,val in records])])
    return result


def project(num,den):
    w = bootstrap(len(num))
    d = w@den
    if np.quantile(d,.025)<=0:
        return 'weak-denominator'
    point = num.sum()/den.sum()
    lo,hi = np.quantile((w@num)/d,[.025,.975])
    return f'{point:+.4f}[{lo:+.4f},{hi:+.4f}]'


def summarize(cells):
    print('Feedback. Independent-panel cross products. D0=mean G_T, J=half difference G_D, M=negative half difference G_P.')
    print('M=gate+prob, gate on mean P, prob mean Jacobian on negative half-difference of probabilities.')
    print('G=direct+J+M, C=common descent. W=half difference of weights. K=mean symmetric KL/4 (full parameter space).')
    print('First six entries are inner products of D0 with D0,J,M,gate,prob,G. Then GG CC, W products same six, K.')
    for (d,n,p,t),parts in cells.items():
        for part,v in parts.items():
            if part=='all' or t==512:
                print(d,n,p,t,part,' '.join(f'{x:.7g}' for x in v.mean(0)))
    print('Pooled widths. Each effect relative to D0^2 or K, with paired 95% intervals. J-M positive means M more opposing.')
    for (d,n,p,t),parts in cells.items():
        if d!=4:
            continue
        v = (parts['all']+cells[16,n,p,t]['all'])*.5
        dd,j,m,gate,prob,dg,gg,cc,wd,wj,wm,wg,wp,wt,k = v.T
        print(n,p,t,'J',project(j,dd),'M',project(m,dd),'J-M',project(j-m,dd),
              'gate',project(gate,dd),'prob',project(prob,dd),'G',project(dg,dd))
        print(n,p,t,'GG/CC',project(gg,cc),'GG/DD',project(gg,dd),
              'W.prob/K',project(wp,k),'W.model/W.direct',project(wm,wd),
              'W.prob negative seeds',sum(wp<0),'/',len(wp))


def run(root,count,steps):
    out = {}
    print('trajectory panels PCG64 947700+n,947800+n',count,'orbits at',steps)
    for n in (3,10):
        designs = [orbit(n,j+n,count) for j in (947700,947800)]
        for d in (4,16):
            tic = time.process_time()
            if root is None:
                w = np.stack([flat(initialize(j,(d,n))) for j in range(4)]).reshape(2,2,-1)
            else:
                w = np.load(root/f'weights{d}_{n}.npz')['w'].astype(float)
            for p in ('H' if n==3 else 'HE'):
                mode = 'E' if n==3 else p
                for t in steps:
                    idx = [keys(n).index((p+q,t)) for q in 'YZ'] if root is not None else [0,1]
                    rows = [diagnostics(d,n,r[idx],designs,mode,root is None and i==0)
                            for i,r in enumerate(w)]
                    out[d,n,p,t] = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
            print('cost',d,n,len(w),round(time.process_time()-tic,3),flush=True)
    if root is not None:
        summarize(out)
    else:
        assert all(np.isfinite(v).all() for row in out.values() for v in row.values())
        print('two endpoint VJPs match direct gradients, all finite')


if __name__ == '__main__':
    setup()
    run(None if sys.argv[1]=='pilot' else Path(sys.argv[1]),int(sys.argv[2]),list(map(int,sys.argv[3:])))
