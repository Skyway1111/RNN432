"""Preliminary disjoint refinement comparisons on development weights."""
import sys
from time import process_time
import numpy as np

from choice import *

if __name__=='__main__':
    n = int(sys.argv[1])
    m = int(sys.argv[2])
    pa = sys.argv[3]
    x,b,t = [normal(s,k) for s,k in zip((1937400,1937401,1937402),(n,m,32768))]
    a = answer(t)
    pl = Design(x,pa,0)
    table = []
    for idx in (0,1,2,3,-1,-2):
        age,w = next((k,w) for k,w in models(idx) if k==4096)
        c,log = pl.fit(choices(w,x),46,2e-6,0)
        z,z2 = (scores(v,pa,0,c) for v in (b,t))
        y,y2 = (choices(w,v) for v in (b,t))
        base = rates(z2.argmax(1),y2,a)
        print(pa,idx,age,digest(*w),log,np.round(base,6))
        table.append((z,z2,y,y2,base))
    for key in sys.argv[4:]:
        start = process_time()
        f,g = (np.vstack([design(v[j:j+4096],key) for j in range(0,len(v),4096)]) for v in (b,t))
        diff=[]
        for z,z2,y,y2,base in table:
            c,log = fit(z,f,y,steps=20,ridge=.001)
            r = rates((z2+g@c).argmax(1),y2,a)
            diff.append(r-base)
        diff = np.array(diff)
        print(key,len(c),np.round(diff.mean(0),6),np.round(diff[:,0],5),round(process_time()-start,3))
