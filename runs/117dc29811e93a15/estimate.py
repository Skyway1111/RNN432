"""Read one weight vector and integrate its decisions without training or evaluation data."""
from argparse import ArgumentParser
import numpy as np
from study import solve,flux
from higher import recursive
from panel import SETUP

def estimate(w,n,prefix=None,degree=12):
    """w is flat Wi, Wh, Wo. A supplied prefix conditions only on its direction."""
    w=np.asarray(w,dtype=float)
    if w.ndim!=1 or not np.isfinite(w).all() or not 2<=n<=16:
        raise ValueError('expected a finite vector and length 2..16')
    d=round((np.sqrt((n+1)**2+4*w.size)-n-1)/2)
    if not 1<=d<=16 or w.size!=d*(d+n+1):
        raise ValueError('expected width 1..16 and d+d²+nd weights')
    if not 0<=degree<=24:
        raise ValueError('degree must be in 0..24')
    if n==2 and prefix is None:
        from experiments.tiny_sectors import sectors
        arcs=list(sectors((w[:d],w[d:d+d*d].reshape(d,d),w[-2*d:].reshape(2,d))))
        p=sum(mass for mass,sign,y in arcs if (sign>0)==y)
        return dict(scope='full',probability=float(p),series_bound=0.,mac=None,regions=len(arcs))
    if prefix is not None or n==4:
        if n<4 or degree<n-5:
            raise ValueError('three-symbol suffix requires n>=4 and degree>=n−5')
        if prefix is None:
            v=np.array([[1.],[-1.]])
        else:
            x=np.asarray(prefix,dtype=float)
            norm=np.linalg.norm(x)
            if x.shape!=(n-3,) or not np.isfinite(norm) or norm==0 or len(np.unique(x))!=n-3:
                raise ValueError('expected n−3 distinct finite entries with finite nonzero norm')
            v=(x/norm)[None,:]
        r=solve(w,n,v,degree)
        p,c,leaves,bound=r[:,0].mean(),r[:,1].sum(),r[:,3].sum(),flux(n,degree)[1]
    else:
        if n>8 or n+(d+3)*(n-1)>64:
            raise ValueError('full integration exceeds the dimension or plane-mask limit; supply a prefix direction')
        r=recursive(w,n,degree if n>3 else 0)
        p,bound,c,leaves=r[:4]
    return dict(scope='full' if prefix is None else 'conditional',probability=float(p),
                series_bound=float(bound),mac=int(c+SETUP),regions=int(leaves))

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int)
    parser.add_argument('weights',help='NumPy .npy file with flat weights or rows of weights')
    parser.add_argument('--row',type=int)
    parser.add_argument('--prefix',nargs='+',type=float)
    parser.add_argument('--degree',type=int,default=12)
    args=parser.parse_args()
    w=np.load(args.weights)
    print(estimate(w if args.row is None else w[args.row],args.n,args.prefix,args.degree))
