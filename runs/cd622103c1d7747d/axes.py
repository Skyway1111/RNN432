from scipy.special import erfc, erfcx
import time
import sys
import numpy as np
from line import *
from common import CACHE,CAPS,load,panel
import line

symbols=[125,150,175,200,250,300]


def adjusted(g,r):
    a=g.copy()
    p,_,q,up=g[:,10:14].astype(int).T
    s=g[np.arange(len(g)),p].astype(float)
    m=np.where(up,s,g[np.arange(len(g)),q])
    z=(r*m+s)/np.sqrt(2*(r*r+1))
    scale=3*np.sqrt(np.pi/(2*(r*r+1)))*erfcx(z)
    a[:,24:]=np.column_stack([z,1/erfc(z),scale,scale*np.sqrt(2/np.pi)*np.where(up,r-1,1)/erfcx(s/np.sqrt(2))])
    return a


def test(n,b,reps):
    z=load(CACHE/'dev192.npz')
    ref=z['hits'][:,:n].sum(2)/z['n']
    var=ref*(1-ref)*z['n']/(z['n']-1)
    w=panel(2340000)[:,:n].copy()
    t=time.process_time()
    B=int(CAPS[b])
    m=[2,4,8,16,24,48,72,144,288][b]
    settings=([rule((.06,.22,.68),(.03,.16,.68),.02,.01,0,0,1,0),
               rule((.06,.22,.68),(.03,.16,.68),.02,.01,.45,1,1,0)] if b<4 else
              [rule(tied=.065,follow=.065,gain=.15),
               rule((.06,.22,.7),(.03,.16,.7),.06,.06,.5,6,0,.25)])
    for j in symbols:
        line.engine=lambda wide: fn('slope'+str(j),'physical',[P,I,P,I,P,I,I,P,P,P])
        for conf in settings:
            result=[]
            for s in range(2340402,2340402+reps):
                f=layout(m,s,b>=4)
                g=adjusted(f,j/100)
                y,c,_=line.solve(w,g,conf,B)
                loss=(y-ref)**2-var/z['n']
                risk=loss.mean(1)/(var*2880/B).mean(1)
                result.append([*risk,*((y-ref).mean(1)*1e3),c[:,:,0].mean()/B,(c[:,:,1]<len(f)).mean()])
            print(b,j,conf[12],*np.round(np.mean(result,0),3),*np.round(np.std(result,0)[:2],3),round(time.process_time()-t,1),flush=True)


if __name__=='__main__':
    test(*map(int,sys.argv[1:]))
