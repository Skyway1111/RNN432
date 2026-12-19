"""Development-only fit of fixed phase, global stiffness and frequency controls."""
import numpy as np
from pulse import read, path, waves,kernel,B,T,AGES,D
from az import response
from trials import delta


def calibration(age):
    rows = []
    out = []
    rhos = np.arange(.65,1.151,.005)
    per = []
    for i in range(-1,-13,-1):
        b = read('pilot',i,age)
        r = read('dev',i,age)
        lam = b['val'][0]
        q = b['V'][:,0]
        k,p,n,_ = waves(kernel(lam,age))
        y = np.stack([delta(r[a],b['s'])[:T]@q for a in ('FP','FQ')],1)
        signal = np.stack([p[k-1],n[k-1]],1)*np.sqrt(lam/B)
        rows.append(y)
        out.append(path(lam*rhos,signal[:,:,None],age))
        per.append(lam*response.rates(D,age,1)[0])
    y, z = np.stack(rows),np.stack(out)
    err = ((z-y[...,None])**2).sum((0,1,2))
    phase = np.arctan2(*y[:,-1,::-1].sum(0))
    return np.mean(per), phase, rhos[err.argmin()]


if __name__ == '__main__':
    for age in AGES:
        print(age, *calibration(age))
