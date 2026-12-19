"""Post hoc d4 intervention on d16 seeds, data and learning rate."""
import sys

import numpy as np
import torch

from collect import ROOT, SECOND, digest, load
import panels
import train
from stats import Boot


def report():
    data = load('matched')
    print('\nPost hoc d4 vs d16, n3, 4096, same .01 peak, prefix randomness and seeds',
          SECOND,'to',SECOND+13,'d4 array hash',digest(data))
    src = load('wide')
    b = Boot(len(data['P']))
    out = []
    for sets in (data,src):
        vals = []
        for seed in (1650110,1650111):
            z,_,count,err = panels.summarize(sets,3,4096,'PQ',seed,True,audit=1)
            print('recount',seed,count,err)
            vals.append(.5*(z['P']+z['Q']))
        out.append(.5*(vals[0]+vals[1]))
    for key,i in [('correct',panels.CORRECT),('q',panels.Q),('strict8',panels.STRICT),
                  ('margin',panels.ALPHA),('CE',panels.CE)]:
        b.line('d4 '+key,out[0][:,i])
        b.line('d16−d4 '+key,out[1][:,i]-out[0][:,i])


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='train':
        pairs = [train.run(SECOND+i,(4,3),{'P':4096,'Q':4096},packed=True,peak=.01)
                 for i in range(14)]
        np.savez_compressed(ROOT/'matched.npz',**{k:np.stack([x[k] for x in pairs]) for k in 'PQ'})
    report()
