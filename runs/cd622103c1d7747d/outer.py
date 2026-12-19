import numpy as np
from common import load, CACHE
from explore import aux
import flow

f=flow.layout(128)[0]
a=aux(f)
w=a[:,3].astype(float)
pr=load(CACHE/'path-128-64.npz')
v=pr['hits'].reshape(2,64,2,-1,2).mean((2,4))/pr['levels']
x=(1-v)*w
p,q,r,t=f[:,10:14].astype(int).T
first=np.minimum(p,q);last=np.maximum(p,q)
tag=10*first+last+100*r
print('branch min1 3rd coords',f[:3,:14])
def cat(z):
    print('frac', z.mean().round(3), 'mass',w[z].mean().round(3),
          'miss', x[:,:,z].mean((1,2)).round(4), 'std', x[:,:,z].std(2).mean(1).round(3))
for side in (0,1):
    z=t==side
    cat(z)
    for d in (r<first, (r>first)&(r<last),r>last):
        cat(z&d)
    for d in (last==9,r==9):
        cat(z&d)
    for j in range(4):
        h=f[np.arange(len(p)),r if side else p]
        cat(z&(h>=np.quantile(h[z],j/4))&(h<=np.quantile(h[z],(j+1)/4)))
    # Estimate variance across contexts after stratification.
    for groups in (t, r, tag, tag*4 + (h>0).astype(int)+(h>.5)+(h>1),tag*4 + np.arange(len(t))%4):
        m=groups[z]
        A=np.array([np.bincount(m,y)/np.maximum(1,np.bincount(m)) for y in x[:,:,z].reshape(-1,len(m))])
        print('unexplained sd',np.sqrt(np.square(x[:,:,z].reshape(-1,len(m))-A[:,m]).mean(1)).reshape(2,-1).mean(1))
