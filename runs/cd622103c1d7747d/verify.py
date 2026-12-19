"""Replay selected forecasts, compare recomputed charges and cross-rate fresh references."""
from pathlib import Path
import sys
import numpy as np
from common import CAPS,GROUPS,NSTART,OUT,STREAM,group,load,sha,unpack
from controls import point
from forecast import anchor,bank,fingerprints,MAIN
from observe import REFERENCE,truth
import line
import flow
import refine


def forecasts():
    hits=0
    for g in GROUPS:
        w=group(g)
        a=load(OUT/f'pred{g}.npz')
        np.testing.assert_array_equal(a['model'],[sha(x) for x in w])
        for k,B in enumerate(CAPS):
            j=(13*g+17*k)%NSTART
            pred=a['pred'][j,k]
            p,c=line.estimate(w[j],int(B))
            assert p==pred[0,0] and c==pred[0,1]
            p,c=flow.estimate(unpack(w[j]),int(B))
            assert p==pred[1,0] and c==pred[1,1]
            p,c=refine.estimate(unpack(w[j]),int(B))
            assert p==pred[2,0] and c==pred[2,1]
            if g==1:
                for b,name in enumerate(MAIN[3:],3):
                    p=point(w[j],bank(name,k),False)
                    assert abs(p-pred[b,0])<1e-12
            hits+=1
        if g in (0,1,2):
            j=120
            np.testing.assert_array_equal(np.concatenate([fingerprints(w[j],k) for k in (3,8)]),
                                         a['rays'][j])
    print('Independent single-model replay',hits,'caps × 3 estimators plus 54 point forecasts and 90 ray hashes')
    choice=load(OUT/'selection.npz')
    best=int(choice['score'].argmin())
    assert line.SEED==2341000+best
    from common import panel
    dev=panel(2340099)[:,:48].copy()
    for k,B in enumerate(CAPS):
        y,c,_=line.solve(dev,line.geometry(k),line.schedule(k),int(B))
        np.testing.assert_array_equal(y,choice['values'][best,k])
    print('Selection agreement replay 864 predictions. Layout',line.SEED)


def ratings():
    for g in GROUPS:
        z=load(OUT/f'obs{g}.npz')
        assert int(z['n'])==REFERENCE and z['hit'].shape==(192,2)
        assert np.logical_and(z['hit']>=0,z['hit']<=REFERENCE//2).all()
        assert np.all(z['sample'][...,3]<=CAPS)
        assert np.all(z['sample'][...,2]>0)
        c=load(OUT/f'time{g}.npz')
        assert (z['clock']<=c['matched'][:,:,:2]).all()
        assert (c['matched']>0).all()
        assert (c['times'][...,:6]>0).all()
    for g,i in ((1,120),(2,132)):
        w=group(g)[i]
        for rerate in (False,True):
            a=load(OUT/f'{"rep" if rerate else "obs"}{g}.npz')
            h=truth(w,[2358000 if rerate else 2351000,g,i],REFERENCE,rerate)
            np.testing.assert_array_equal(h,a['hit'][i])
            print('Exact repeated count',g,2160000+i,rerate,*h)


if __name__=='__main__':
    if 'ratings' not in sys.argv:
        forecasts()
    if 'forecasts' not in sys.argv:
        ratings()
