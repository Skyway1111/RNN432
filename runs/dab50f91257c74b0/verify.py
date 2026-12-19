"""Reproduce one complete record per suite type; recompute the decisive arithmetic score."""

import numpy as np
from audit import compare,check,dual
from common import CAPS,GROUPS,NS,ROOT,sha,read,weights
from forecast import predict,INDEX
from reference import observe,PANEL,rerate
from scores import Panel


def matches(row,data,i):
    for key,value in row.items():
        saved=data[key][i]
        if np.asarray(value).dtype.kind=="f":
            np.testing.assert_allclose(value,saved,atol=2e-12,rtol=1e-13,equal_nan=True)
        else:
            np.testing.assert_array_equal(value,saved)


def main():
    for g in range(len(GROUPS)):
        pred=read(ROOT/f"pred{g:02}.npz")
        obs=read(ROOT/f"obs{g:02}.npz")
        np.testing.assert_array_equal(pred["model"],obs["model"])
        assert len(pred["model"])==NS[g]
        for i in range(NS[g]):
            assert sha(weights(g,i).flat())==pred["model"][i]
        if g in (0,1,2,6,14,20):
            i={0:191,1:0,2:37,6:5,14:2,20:63}[g]
            w=weights(g,i)
            matches(predict(w,g<3,g==1,GROUPS[g][1]==.002,i<64),pred,i)
            matches(observe(w,g,i,PANEL[g]),obs,i)
            assert np.max(check(w,[2248003,g,i]))<1e-9
            assert np.max(dual(w,8))<1e-9
            val,c=compare(w,256)
            np.testing.assert_allclose([val,c],pred["table"][i,8,0,:2],rtol=0,atol=1e-12)
            print("Replayed",g,2160000+i,sha(w.flat())[:12])
    q=Panel(1)
    extra=read(ROOT/"repeat.npz")
    for h in range(2):
        hits=rerate(weights(1,0).flat(),2**22,[2248005,1,0,h])
        assert hits==extra["hist"][0,h]
    print("Replayed independent full-network rerating for seed 2160000")
    print("Primary refined risk versus dense, active and cross-half residual")
    for b in (0,1,2,3,4,5,6,8):
        avg=0.
        var=0.
        cross=0.
        act=0.
        for i in range(192):
            x=q.d.table[i,b,INDEX["refined"],0]
            h=q.o.hist[i,:,1].sum(-1)
            k=int(h.sum())
            n=int(q.o.hist[i,:,0].sum())
            r=k/n
            avg+=(x-r)**2-r*(1-r)/(n-1)
            cross+=(x-h[0]/(n//2))*(x-h[1]/(n//2))
            u=k*(n-k)/(n*(n-1))
            var+=u/(int(CAPS[b])//2880)
            act+=u/int((CAPS[b]-272)/q.o.pilot[i,0])
        np.testing.assert_allclose(avg/var,q.errors(b,"refined").mean()/q.dense[:,b].mean(),atol=1e-12,rtol=0)
        np.testing.assert_allclose(avg/act,q.errors(b,"refined").mean()/q.sparse[:,b].mean(),atol=1e-12,rtol=0)
        print(CAPS[b],avg/var,avg/act,cross/var)
    print("All 3008 identities and six full paired records passed.")


if __name__=="__main__":
    main()
