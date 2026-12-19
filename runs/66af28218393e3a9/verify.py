"""Recount primary endpoints independently from saved trajectories and decisions."""
import hashlib
import sys

import numpy as np
import torch

from decide import ARMS, ROWS
from learn import setup
from task import CELLS, START, TMP


def verify(count):
    with np.load(TMP/'metrics.npz') as z:
        saved = dict(zip(z['keys'],z['stats']))
    digest = hashlib.sha256()
    checks = 0
    largest = 0

    def compare(k,actual):
        nonlocal largest,checks
        expected = saved[k][j,m]
        err = abs(np.asarray(actual)-expected).max()
        assert np.allclose(actual,expected,atol=1e-13,rtol=1e-12), (k,seed,d,n,actual,expected)
        largest = max(largest,err)
        checks += 1

    for m,seed in enumerate(range(START,START+count)):
        for j,(d,n) in enumerate(CELLS):
            with np.load(TMP/f'train-{seed}-{d}-{n}.npz') as tr:
                for k in ('initial','snap','counts','scale'):
                    digest.update(tr[k].tobytes())
                w = torch.tensor(tr['snap'][1:,0],dtype=torch.float64)
                v = w-torch.tensor(tr['initial'])
            with np.load(TMP/f'force-{seed}-{d}-{n}.npz') as force:
                b,c = [torch.tensor(force['g'][:,list(force['keys']).index(k),d:d*(1+d)]) for k in 'BC']
                compare('G.pair',[(b[0]@c[1]+b[1]@c[0])/2,b[0]@b[1],c[0]@c[1]])
            for it,t in enumerate(('128','512')):
                for pair in ('BC','NZ'):
                    x,y = (v[it,ARMS.index(k),d:d*(1+d)] for k in pair)
                    compare(t+'.'+pair+'.r',[x@y,x@x,y@y])
                for a,h in zip('BC',(b,c)):
                    u = v[it,ARMS.index(a),d:d*(1+d)]
                    prod = u*h.sum(0)
                    ok = (prod>0).sum().item()+.5*(prod==0).sum().item()
                    compare(t+'.sign.'+a+'.G',[ok/(d*d),1,1])
                for a,k in [('LF','Z'),('JI','Z'),('lf','K'),('vu','K')]:
                    y = w[it,ARMS.index(k)]-w[it,ARMS.index('N')]
                    x = w[it,ARMS.index(a[0])]-w[it,ARMS.index(a[1])]
                    compare(t+'.diff.'+a,[x@y,y@y,y@y])
            raw = np.load(TMP/f'decide-{seed}-{d}-{n}.npy')
            digest.update(raw.tobytes())
            initial = raw[:,0].ravel().astype(int)&15
            z = (raw[:,-len(ARMS):].transpose(1,0,2).reshape(len(ARMS),-1)&15)
            nn,zz = z[ARMS.index('N')],z[ARMS.index('Z')]
            # Tables of old / learned N / learned Z decisions.
            tab = np.bincount(initial*n*n+nn.astype(int)*n+zz,minlength=n**3).reshape(n,n,n)
            same = np.trace(tab.sum(0))
            unchanged = np.einsum('iii',tab)
            total = ROWS*2
            compare('512.NZ.same',[same/total,1,1])
            compare('512.NZ.new',[(same-unchanged)/total,1,1])
            for k in 'FLIJKfluv':
                q = z[ARMS.index(k)]
                matches = int(np.count_nonzero(q==zz))-int(np.count_nonzero((q==zz)&(q==nn)))
                compare('512.q.'+k,[matches,total-same,total-same])
    print('Audit',count,'starts x',len(CELLS),'cells',checks,'sufficient-statistic checks, maximum discrepancy',largest)
    print('All training states, minibatch counters, matched doses and decisions SHA256',digest.hexdigest())


if __name__=='__main__':
    setup()
    verify(int(sys.argv[1]))
