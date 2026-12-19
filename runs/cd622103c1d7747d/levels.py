import sys
import numpy as np
from common import CACHE,CAPS,panel,load
from tilt import grid
from line import rule,solve
from explore import aux


def series(k,seed):
    lo1=(.06,.22,.68); hi1=(.03,.16,.68)
    lo2=(.063,.24,.7); hi2=(.04,.19,.7)
    settings=dict(z=rule(lo1,hi1,.02,.01,0,0,1,0),
                  w=rule(lo1,hi1,.02,.01,.5,1,1,0),
                  x=rule(lo2,hi2,.015,.015,.5,6,1,0),
                  y=rule(lo2,hi2,.015,.025,.45,6,0,.15),
                  b=rule(lo1,hi1,.06,.06,.5,6,0,.25),
                  c=rule(tied=.06,follow=.065,gain=.15),d=rule())
    for tail in (0,2) if k<4 else (2,):
        m=[2,4,8,16,24,48,72,144,288][k]
        f,z=grid(m,seed,strata=9 if m>=24 else 0,tail=tail)
        g=np.column_stack([f,aux(f)])
        for name,rule0 in settings.items():
            if (k<3 and name in 'bcd') or (k>=6 and name in 'zwxy'):
                continue
            yield str(tail)+name,g,rule0


def compare(n,S,ks):
    a=load(CACHE/'dev192.npz')
    ref=a['hits'][:,:n].sum(2)/a['n']
    var=ref*(1-ref)*a['n']/(a['n']-1)
    w=panel(2340000)[:,:n].copy()
    for k in ks:
        results={}
        for seed in range(2340200,2340200+S):
            for name,g,cf in series(k,seed):
                y,c,_=solve(w,g,cf,CAPS[k])
                loss=(y-ref)**2-var/a['n']
                risk=loss.mean(1)/(var*2880/CAPS[k]).mean(1)
                results.setdefault(name,[]).append([*risk,c[:,:,0].mean()/CAPS[k],(c[:,:,1]<len(g)).mean()])
        for name,r in results.items():
            print(k,name,*np.round(np.mean(r,0),3),*np.round(np.std(r,0)[:2],3),flush=True)


if __name__=='__main__':
    compare(int(sys.argv[1]),int(sys.argv[2]),list(map(int,sys.argv[3:])))
