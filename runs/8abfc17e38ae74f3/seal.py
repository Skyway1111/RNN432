"""Independently rebuild the pre-outcome selection and inspect only planned forecasts."""
import numpy as np
from risk import digest, forecast
from train import WORK, R, END, STEP
from collect import HELD, CUT

def verify():
    z=dict(np.load(WORK/'lock.npz'))
    for age in (0,8192,CUT):
        for k,p in forecast(age).items():
            np.testing.assert_array_equal(z[f't{age}_{k}'],p)
    risk=z['t16384_pressure'][...,0]
    r=z['w16384']
    candidates=[]
    for i in HELD:
        ids=np.flatnonzero((z['first'][i]==0)&(r[i]<0))
        k=ids[np.argmin(risk[i,ids])]
        m=min((e for e in ids if e!=k),key=lambda e:abs(r[i,e]-r[i,k]))
        candidates.append((i,k,m))
    np.testing.assert_array_equal(sorted(candidates,key=lambda x:risk[x[0],x[1]])[:64],z['selected'])
    print('lock replay',digest(z))
    print('cutoff',CUT,'ever breached',np.count_nonzero(z['first']),'models',np.any(z['first'],axis=1).sum())
    i,k,m=z['selected'].T
    print('target n, R, sham R, median |difference|, predicted target R, sham R',len(i),
          r[i,k].mean(),r[i,m].mean(),np.median(abs(r[i,k]-r[i,m])),risk[i,k].mean(),risk[i,m].mean())
    print('top-input senders selected target/sham',z['top16384'][i,k].sum(),z['top16384'][i,m].sum())
    if (WORK/'v143.npy').exists():
        d={}
        for i in HELD:
            virtual=np.load(WORK/f'v{i:03d}.npy')
            np.testing.assert_array_equal(virtual[0,0,R],z['w0'][i])
            d[str(i)]=virtual[:,0,R]
        print('B128 virtual R forecasts',digest(d))
if __name__=='__main__':
    verify()
