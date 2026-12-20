"""Local check only. Rewind to the same fork for each counterfactual update."""
from common import *

def tangent(path=root/'tangent.npz'):
    pool=gen(5602000,POOL)
    val=gen(5608100,32).transpose(1,0,2).copy().reshape(1,10,-1)
    out=[]
    for i in range(N):
        s=np.load(cache/f'main{i}.npz')['prefix']
        base=np.zeros_like(s)
        base[0]=s[0]
        train(base,0,val)
        assert np.array_equal(base[0],s[0])
        dv=10*base[1].astype('d')
        contrasts=[]
        for k in (i,i^1):
            z=mask(f'o{k}')[:32]
            a,b=exchange(pool[FORK:FORK+32],pool[LATE:LATE+32],z)
            changes=[]
            for j in range(32):
                p,m=s.copy(),s.copy()
                train(p,FORK,a[j:j+1])
                train(m,FORK,b[j:j+1])
                delta=p.astype('d')-m
                # First-moment difference is .1 times the gradient difference.
                changes.append([-dv@delta[0],10*(dv@delta[1]),np.linalg.norm(delta[0])])
            contrasts.append(changes)
        out.append(contrasts)
    measurements=np.asarray(out)
    np.savez_compressed(path,stats=measurements)
    print('tangent',digest(measurements),measurements.shape,'CPU',cpu())
if __name__=='__main__': tangent()
