"""Exploratory attribution of the additional same-input sign comparison after transfer."""
from archive import *


def study():
    q=load('main')
    meta=cohort(load('prefix'),'main')
    n=len(q['seed'])
    i=np.arange(n)
    k,p=meta['k'][:n],meta['p'][:n]
    warm=q['warm'][:,[NAMES.index(x) for x in ('N','S')]]
    before=sides(warm[:,:,0])==0
    after=sides(q['late'][:,-1,[NAMES.index(x) for x in ('N','S')]])==0
    init=np.stack([exchange(pair,idx)[:,0] for pair,idx in zip(warm,k)])
    print('Same input signs and two strict winners after transferring A,C. Exploratory.')
    print('Checkpoints including immediately after transfer',np.r_[END,AFTER])
    for tag in ('S_AC','N_AC','S_raw','N_raw'):
        role=SWAPS.index(tag)
        recipient=int(tag.startswith('S'))
        donor=1-recipient
        w=np.concatenate([init[:,None,role],q['late'][:,:,len(NAMES)+role]],axis=1)
        A=p[:,None]*w[i,:,1-k]
        B0=p[:,None]*w[i,:,k]
        D=p[:,None]*(w[i,:,9-k]-w[i,:,7-k])
        E=p[:,None]*(w[i,:,8+k]-w[i,:,6+k])
        assert (B0>0).all() and (E<0).all()
        y=sides(w)==0
        window=y&(A>0)
        final=window[:,-1]
        base=after[:,recipient].astype(int)
        normal=(y[:,-1]&~final).astype(int)
        print(tag,'all both',y.sum(axis=0),'same-sign both',window.sum(axis=0))
        print('  all final gains/losses vs unedited, opposite-input gains/losses',
              (y[:,-1]>base).sum(),(y[:,-1]<base).sum(),(normal>base).sum(),(normal<base).sum())
        print('  within final same-sign both, now same-sign both',window[final].sum(axis=0))
        print('  warm recipient/donor and late unedited recipient/donor both',
              *before[final][:,[recipient,donor]].sum(axis=0),*after[final][:,[recipient,donor]].sum(axis=0))
        print('  immediate positive A, D, both, strict both', (A[final,0]>0).sum(),
              (D[final,0]>0).sum(),((A[final,0]>0)&(D[final,0]>0)).sum(),y[final,0].sum())
        early=before[:,recipient]&~before[:,donor]
        print('  warm recipient both and donor sole, of those final same-sign both',early.sum(),(early&final).sum())
        K,C=w[i,:,2+3*k],w[i,:,3+k]
        r,J=w[i,:,5-3*k],w[i,:,4-k]
        tj=-r-J*B0/A
        tk=-K-C*A/B0
        assert np.all(((D>0)&(tj<tk)&(A*D+B0*E<0))[final,-1])
        exact=np.array([geometry(row)[1][1:3] for row in w[final,-1]])
        error=abs(exact[:,0]-(.5+np.arctan(tj[final,-1])/(2*np.pi))).max()
        assert error<1e-12 and exact[:,1].max()<=.875+1e-12
        print('  tie, accuracy min/median/max, analytic tie max error',
              np.quantile(exact,[0,.5,1],axis=0).T,error)


if __name__=='__main__':
    study()
