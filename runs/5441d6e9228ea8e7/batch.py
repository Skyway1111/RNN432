"""Actual end-to-end amortization challenge. Setup performed once per independent batch."""
import sys
from time import perf_counter_ns
import numpy as np

from controls import timed_weights, pin, load_ticks, iid
from fast import DIR, CACHE, CAPS, pack, all_points, run
from measure import tile
from reuse import Prepared


def ordered(x):
    den=np.abs(x[0].astype(float))
    u=np.divide(x[1],den,out=np.copysign(np.full(len(den),np.inf),x[1]),where=den>0)
    return np.ascontiguousarray(x[:,np.lexsort((u,x[0]>0))])


def challenge(j,ws,g,state,reps,models):
    cap=CAPS[j]
    with np.load(DIR/f'clock0_{j}.npz') as z: nf,nb,no=z['grant'][0]
    path=CACHE/'hybrid.raw'
    fixed=Prepared.build(cap,5462000)
    fixed.save(path)
    read=Prepared.load(path)
    np.testing.assert_array_equal(fixed.table.view('u4'),read.table.view('u4'))
    assert fixed(ws[0])==read(ws[0])
    ppath=CACHE/'points.raw'
    p=pack(all_points(cap,5462000))
    p.tofile(ppath)
    tiles=[tile(n,k) for k,n in enumerate((nf,nb,no))]
    def one(arm,order,seed):
        t=perf_counter_ns()
        if arm in (0,1,2):
            f=(fixed if arm==0 else Prepared.load(path) if arm==1 else Prepared.build(cap,seed))
            value=sum(f(ws[i])[0] for i in order)
        elif arm in (3,4,5):
            table=(p if arm==3 else np.fromfile(ppath,dtype='f') if arm==4 else pack(all_points(cap,seed)))
            value=sum(run(ws[i],table)[1][0,0] for i in order)
        elif arm==6:
            value=sum(iid(5,ws[i],nf,state,tile=tiles[0])[1] for i in order)/nf
        else:
            n=nb if arm==7 else no
            x=np.empty((11,n),'f')
            iid(3,ws[0],n,state,x)
            if arm==8: x=ordered(x)
            value=sum(iid(0 if arm==7 else 6,ws[i],n,state,x,tiles[arm-6])[1] for i in order)/n
        return (perf_counter_ns()-t)/len(order),value
    result=np.empty((len(models),reps,9))
    for k in range(reps):
        for r in g.permutation(len(models)):
            order=g.integers(len(ws),size=models[r])
            values=np.zeros(9)
            for arm in g.permutation(9):
                result[r,k,arm],values[arm]=one(arm,order,5468000+100*j+10*k+r)
            assert values[0]==values[1] and values[3]==values[4]
    print('cap',cap,'models',models,'iid n',nf,nb,no,'us per W',np.round(np.median(result,1)/1e3,3),flush=True)
    return result


if __name__=='__main__':
    quick='quick' in sys.argv
    before=load_ticks()
    ws=timed_weights(5467998)
    g=np.random.default_rng(5467999)
    state=g.bit_generator.random_raw(32)
    models=[1,8] if quick else [1,8,32,192]
    for i in range(3): Prepared.build(CAPS[3],5467980+i)
    core=pin(before)
    names=['H','H-read','H-gen','P','P-read','P-gen','fresh','plain','sorted']
    print('order',names)
    result=[challenge(j,ws,g,state,1 if quick else 5,models) for j in ([0,3] if quick else range(4))]
    if not quick: np.savez(DIR/'batch.npz',ns=np.array(result),core=core,names=names,models=models)
