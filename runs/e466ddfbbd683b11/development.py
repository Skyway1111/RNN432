"""Only the 14 already studied P starts from 3411fdb. No new seed data."""
import sys
import time

import numpy as np
import torch

from cube import Cube,panel
from engine import CACHE,start,evolve,pack,angular,groups

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def run(count,stress):
    prev = np.load(CACHE/'wide.npz')['P']
    x = Cube(panel(1650110,1024),'P')
    print('d16 archived strict8, flip, acc, T, demand across time:')
    for j in [6,8,10,11,12,13,14]:
        rows = [x.measure(x.forward(v)[0])[0] for v in prev[:,j]]
        print(j, *(round(np.mean([r[k] for r in rows]),5) for k in 'S flip acc T demand'.split()))
    def summary(w):
        m = x.measure(x.forward(w)[0])[0]
        return np.array([m[k] for k in 'S acc T abs demand flip'.split()])
    arms = {}
    def record(key,w):
        arms.setdefault(key,[]).append(summary(w))
    for i in range(count):
        t = time.process_time()
        seed = 1651000+i
        state = start(seed,16)
        rng = torch.Generator().manual_seed(seed+1000000)
        tr = torch.randn(4096,1024,3,generator=rng)
        np.testing.assert_array_equal(tr[0],torch.randn(1024,3,generator=torch.Generator().manual_seed(seed+1000000)))
        data = pack(tr.numpy(),'P')
        natural,log = evolve(state,0,data,[2048,4096])
        fork,truth = natural
        record('archive',prev[i,-1])
        record('actual',truth[0])
        field = {}
        for bl,power in ([(1,4)] if stress else [(8,4),(4,4),(4,5),(2,5),(2,6),(1,4),(1,5)]):
            f,_ = evolve(fork,2048,angular(1650200,2048//bl,power),[4096],block=bl)
            field[bl,power] = f[0,0]
            record('field%d.%d'%(bl,power), f[0,0])
        tt,gg,_ = x.lin(field[1,4 if stress else 5])
        ix = tt.argsort()
        if stress:
            for fake in (False,True):
                pulses=groups(1650203,2048,4,'P',fake)
                for amp in (.25,.5):
                    for direction in (-1.,1.):
                        edit,v=evolve(fork,2048,data[2048:],[4096],pulse=pulses,
                                      rows=ix[-4:],dose=amp*direction*log[2048:,0],target=True)
                        record(('fake' if fake else 'coupled')+'%+.2f'%(amp*direction),edit[-1,0])
            print('pressure',seed,'cost',round(time.process_time()-t,3),flush=True)
            continue
        for tag,rows in [('H',ix[-4:]),('L',ix[:4])]:
            for amp in [.10,.25,.5,1.]:
                for direction in [-1.,1.]:
                    edit,v=evolve(fork,2048,data[2048:],[4096],pulse=angular(1650201,128,5),
                                   rows=rows,dose=amp*direction*log[2048:,0])
                    record(tag+'%+.2f'%(direction*amp),edit[-1,0])
        print('archive development seed',seed,'cost',round(time.process_time()-t,3),'s',flush=True)
    print('d16 arm S acc T abs demand flip, MAE(S) vs native P')
    for arm,a in arms.items():
        diff = abs(np.asarray(a)[:,0]-np.asarray(arms['actual'])[:,0]).mean()
        print(arm,*np.round(np.mean(a,0),5),round(diff,5))


if __name__=='__main__':
    run(int(sys.argv[1]),len(sys.argv)>2)
