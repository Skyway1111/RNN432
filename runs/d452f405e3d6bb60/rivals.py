"""Controls estimated from 48 previously scored starts. No fitting on new acquisitions."""
import numpy as np
from pathlib import Path


def features(canonical,t,motion):
    a,c,l,j,d,b,k,e=canonical[:,0].T
    va,vc=canonical[:,2,:2].T
    ma,mc=canonical[:,1,:2].T
    la,lc=np.log(np.maximum(1e-300,np.abs([a,c])))
    size=.5*np.log(np.maximum(1e-300,a*a+c*c))
    matrix=np.column_stack([t,la,lc,size,d,l,j,b,e,np.log(va),np.log(vc),ma/(va**.5+1e-8),
                            mc/(vc**.5+1e-8),motion])
    return dict(clock=t[:,None],amplitude=size[:,None],weak=la[:,None],link=lc[:,None],
                contrast=d[:,None],moments=matrix[:,:-1],growth=motion[:,None],all=matrix)


def simpler(canonical,t,motion):
    d=np.load(Path(__file__).with_name('development.npz'))
    X=features(d['canonical'],d['t'],d['motion'])
    Y=np.column_stack([d['neg'],d['rev'],d['release']])
    new=features(canonical,t,motion)
    out={}
    for key,m in X.items():
        x=(m-m.mean(0))/m.std(0)
        z=(new[key]-m.mean(0))/m.std(0)
        ridge=1 if x.shape[1]>1 else 0
        f=np.linalg.solve(x.T@x+ridge*np.eye(x.shape[1]),x.T@(Y-Y.mean(0)))
        out[key]=(Y.mean(0)+z@f).clip(0,512)
    return out
