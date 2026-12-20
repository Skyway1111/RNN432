"""Finish every unresolved small case by exact enumeration, independent of the LP."""
import numpy as np
from data import HERE, ROOT, draw, tiny
from audit import cells
from exact import Case, static_coeffs


if __name__ == '__main__':
    train,weights = tiny()
    with np.load(HERE/'tiny.npz') as f:
        sign = f['counts'][...,0]
        details = f['details']
    for j,i,step in np.argwhere(sign==0):
        n = sign.shape[1]
        p,x,y,_ = draw(ROOT+6000+int(j),n,3)
        c = Case(static_coeffs(weights[j,step],4),p[i,0],x[i],y[i])
        ok,num = cells(c,c.radius(8))
        print('tiny ambiguous',train[j],i,(2048,8192,32768)[step],
              'exact cell verdict',ok,'visited',num,'D,T',details[j,i,step,1:3])
        sign[j,i,step] = 1 if ok else -1
    print('4x3 exact reachable after cell enumeration', (sign>0).sum((0,1)),(sign>0).mean((0,1)))
