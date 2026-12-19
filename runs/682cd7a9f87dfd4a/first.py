"""Independent replay of the first gradient in every training arm."""
import sys
import numpy as np
import torch as th

from acquire import GROUP,BLOCK,load
from check import oracle
from train import setup,resources,Trainer
from spec import *


def capture(n):
    kernel = setup()
    tr = Trainer(kernel,GROUP,ARMS)
    for i in range(0,n,BLOCK):
        stop = min(BLOCK,n-i)
        state = load('pre',i)['state'][:,0]
        sites = load('forecast',i)['sites']
        observed = load('active',i)['w'][:,:,0]
        data = []
        for a in range(0,stop,GROUP):
            tr.start(state[a:a+GROUP],CUT,FIRST+i+a+4000,sites[a:a+GROUP])
            tr.advance(1)
            np.testing.assert_array_equal(tr.state()[:,:,0],observed[a:a+GROUP])
            data.append((tr.x.cpu().numpy(),tr.w.grad.view(GROUP,len(ARMS),432).cpu().numpy(),
                         tr.coins.cpu().numpy(),tr.terms.view(GROUP,len(ARMS),5)[:,0,1:].cpu().numpy()))
        x,g,coins,parts = [np.concatenate(p) for p in zip(*data)]
        np.savez(CACHE/f'grad{i}.npz',x=x,g=g,coins=coins,parts=parts)
        print('all captured first-step weights match',i,len(x),digest(x,g,coins,parts))
    resources()


def verify(n):
    th.set_num_threads(1)
    errors = []
    for i in range(0,n,BLOCK):
        z = load('pre',i)['state'][:,0,0]
        sites = load('forecast',i)['sites']
        with np.load(CACHE/f'grad{i}.npz') as f:
            x,g,coins,parts = [f[k] for k in ('x','g','coins','parts')]
        for k in range(min(len(x),n-i)):
            j,b = sites[k]
            ref,aux = oracle(z[k],x[k],j,b,ARMS,coins[k])
            diff = ref-g[k]
            rel = np.linalg.norm(diff,axis=1)/np.linalg.norm(ref,axis=1)
            errors.append([abs(diff).max(),rel.max(),np.max(abs(aux-parts[k]))])
            for l,arm in enumerate(ARMS):
                pos,part,mask = SPEC[arm]
                if part==0 and abs(mask) not in [7,8,9]:
                    off = np.ones(432,bool)
                    off[16+17*(b if arm in ('other','CEother') else j)] = False
                    np.testing.assert_array_equal(g[k,l,off],g[k,0,off])
    errs = np.array(errors)
    print('independent gradients',n,len(ARMS),'absolute, relative, term absolute errors median p90 p99 max')
    print(np.quantile(errs,[.5,.9,.99,1.],axis=0))
    print('largest relative examples',np.argsort(-errs[:,1])[:5]+FIRST)
    assert errs[:,1].max()<.01 and np.isfinite(errs).all()


if __name__=='__main__':
    (capture if sys.argv[1]=='gpu' else verify)(int(sys.argv[2]))
