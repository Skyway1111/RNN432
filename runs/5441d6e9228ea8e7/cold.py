"""Compare fresh processes on prebuilt native libraries with a warm OS file cache."""
import sys
import subprocess
import time
import numpy as np

from controls import timed_weights, iid, load_ticks, pin
from fast import DIR, CACHE, CAPS, all_points, pack, run
from measure import tile
from reuse import Prepared


def test(quick):
    before=load_ticks()
    ws=timed_weights(5469600)[:1 if quick else 18]
    g=np.random.default_rng(5469601)
    paths=[CACHE/f'cold{k}.bin' for k in range(4)]
    warm=[Prepared.build(cap,5462000) for cap in CAPS]
    cpu=pin(before)
    t=np.empty((4,len(ws),3,2))
    for j,cap in enumerate(CAPS):
        h=warm[j]
        p=pack(all_points(cap,5462000))
        h.save(paths[0])
        p.tofile(paths[1])
        n=int(np.load(DIR/f'clock0_{j}.npz')['grant'][0,0])
        argv=[['H',paths[2],paths[0]],['P',paths[2],paths[1]],
              ['fresh',paths[2],paths[3],str(n),str(tile(n,0))]]
        for i in g.permutation(len(ws)):
            w=ws[i]
            state=g.bit_generator.random_raw(32)
            w.tofile(paths[2])
            state.tofile(paths[3])
            ref=[h(w)[0],run(w,p)[1][0,0],iid(5,w,n,state,tile=tile(n,0))[1]/n]
            for k in g.permutation(3):
                start=time.perf_counter_ns()
                response=subprocess.check_output([CACHE/'one',*argv[k]])
                ns=time.perf_counter_ns()-start
                y,kernel=response.split()
                t[j,i,k]=ns,int(kernel)
                assert abs(ref[k]-float(y))<1e-14
        print(cap,'new process/kernel us for H, P, fresh',np.median(t[j],0)/1000,flush=True)
    if not quick: np.savez(DIR/'cold.npz',t=t,core=cpu)


if __name__=='__main__': test('quick' in sys.argv)
