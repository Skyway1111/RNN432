"""One-thread replay cost on the first 24 selected cuts, including noise and clock scoring."""
import platform
import sys
from time import perf_counter,process_time

import numpy as np

from geometry import regions,support
from model import ROOT,WORK,WARM,lib,table,evolve,native,rng
from predict import MODELS
from record import events
from study import load


def stamp():
    return np.array([process_time(),perf_counter()])


def run(root):
    print('\nSpeed check',platform.python_version(),platform.machine(),'NumPy',np.__version__)
    s=load(root/'screen.npz')
    f=load(root/'forecast.npz')
    take=np.flatnonzero(s['take'])[:24]
    start=stamp()
    lib()
    table()
    print('Cached library open, import SciPy and build radial table, CPU wall seconds',stamp()-start)
    times=np.zeros((2,2))
    for j in (0,1):
        start=stamp()
        samples=[]
        for i in take:
            t=int(s['stop'][i])
            seed=int(s['seed'][i])
            z=s['z'][i]
            if j==0:
                path=evolve(z,t,WARM-t,rng(seed,10))
            else:
                path=native(z,t,WARM,rng(seed,70),True)
            samples.append(np.r_[events(path),support(regions(path[-1,0],int(s['p'][i])))])
        times[j]=stamp()-start
        method=MODELS.index(('field','MC')[j])
        np.testing.assert_array_equal(samples,f['samples'][:len(take),method,0])
    print('Exact replay count per method, updates',len(take),np.sum(WARM-s['stop'][take]))
    print('CPU and wall s per complete simulation, field then MC',times/len(take))
    print('Projected CPU and wall s for 24 field vs 4 MC per start',times*np.array([[24],[4]])/len(take))
    print('CPU and wall ratios, 24 field / 4 MC',6*times[0]/times[1])


if __name__=='__main__':
    run(WORK if '--pilot' in sys.argv else ROOT)
