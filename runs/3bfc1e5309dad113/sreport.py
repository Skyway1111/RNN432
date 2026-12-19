"""Quantify restoration by the analytic mean and sensitivity to residual noise."""
import sys
import numpy as np

from archive import gather,validate
from measure import FIELDS
from spec import R,STEPS,load
import report
from report import PIVOT,gain,line,matrix,signs


def restore(p,o,swap,s,ss):
    n=len(p['parts'])
    rng=np.random.default_rng(973124)
    report.DRAWS=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=20000)])/n
    k=swap['w'].shape[2]
    native=o['w'][:,7,:k,R].astype(float)
    projected=o['w'][:,0,:k,R].astype(float)
    a,c=swap['w'][:,:,:,R].astype(float).transpose(1,0,2,3)
    y=native-projected
    u=((a-projected)+(native-c))/2
    pred=p['delta'][:,:k,R]
    print('\nConditional mean swap. A=T+f, C=N−f, f conditional N−T descent.')
    print('All R entries. U=.5*(A−T+N−C). Squared-error gains vs zero.')
    for i,t in enumerate(STEPS[:k]):
        cut=.65 if i==PIVOT else None
        gain(f'U vs N−T +{t}',u[:,i],0.,y[:,i],cut)
        gain(f'forecast vs U +{t}',pred[:,i],0.,u[:,i])
        line(f'U vs N−T sign +{t}',signs(u[:,i],y[:,i]))
        line(f'forecast vs U sign +{t}',signs(pred[:,i],u[:,i]))
    z=s['scores'].mean(3)[:,:,:k]
    other=ss['scores'].mean(3)
    gap=z[:,7]-z[:,0]
    alt=other[:,0]-other[:,1]
    for key in ('D','H'):
        j=FIELDS.index(key)
        line('swap positive N−T '+key,gap[:,PIVOT,j],0)
        line('swap A−C minus .70(N−T) '+key,alt[:,PIVOT,j]-.7*gap[:,PIVOT,j],0)
    print('field t N T A C, N−T A−C U residual')
    for i,t in enumerate(STEPS[:k]):
        for key in ('D','R10','H','L','CE','acc','normD'):
            j=FIELDS.index(key)
            if np.isfinite(z[:,7,i,j]).all():
                x0=[z[:,7,i,j],z[:,0,i,j],other[:,0,i,j],other[:,1,i,j]]
                a=gap[:,i,j]
                b=alt[:,i,j]
                print(key,t,matrix(np.stack([*x0,a,b,(a+b)/2,(a-b)/2],axis=1).mean(0)))
                if i in (PIVOT,k-1):
                    line(f'{key} A−N +{t}',x0[2]-x0[0])
                    line(f'{key} C−T +{t}',x0[3]-x0[1])


if __name__=='__main__':
    stages=('pred','out','swap','score','sscore')
    if 'dev' in sys.argv:
        data=[{k:np.stack([v,v]) for k,v in load(stage,972980).items()} for stage in stages]
    else:
        data=[gather(k) for k in stages]
        validate('sscore',data[-1])
    restore(*data)
