"""Produce independent teacher snapshots, keeping the actual zoo loop and precision."""
import sys
import time

import torch
import numpy as np

from az.zoo import initialize, training, update
from data import CACHE, digest


def train(name, seed, batch_seed, stops):
    net=initialize(seed)
    state=training(net)
    rng=torch.Generator().manual_seed(batch_seed)
    out={}
    t=time.process_time()
    for k in range(1,1+max(stops)):
        x=torch.randn((1024,10),generator=rng)
        update(state,x,x.sort(dim=1, stable=True).indices[:,-2])
        if k in stops:
            parts=[v.detach().numpy().copy() for v in net.parameters()]
            parts[0]=parts[0].ravel()
            assert sum(p.size for p in parts)==432 and all(np.isfinite(p).all() for p in parts)
            for key,v in zip(('Wi','Wh','Wo'),parts): out[f'{k}.{key}']=v
            print('teacher',name,seed,batch_seed,k,digest(*parts),'cpu',round(time.process_time()-t,3),flush=True)
    np.savez(CACHE/(name+'.npz'),**out)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print('torch',torch.__version__,'cpu_threads',torch.get_num_threads(),flush=True)
    if sys.argv[1]=='dev':
        train('pilot',1779900,1779901,(8,1024,2048))
    else:
        for i in map(int,sys.argv[1:]):
            train(f'f{i}',1760000+i,1761000+i,(1024,4096,16384,32768,65536))
