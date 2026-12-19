import time
import sys
import numpy as np
from tilt import grid
from line import rule,solve
from common import CAPS, CACHE, panel,load
from explore import aux,run


def study(n=4,k=8):
    m=[2,4,8,16,24,48,72,144,288][k]
    cap=CAPS[k]
    f,z=grid(m,2340102,strata=9 if m>=24 else 0,tail=2)
    g=np.column_stack([f,aux(f)])
    g[:,-1]*=z
    w=panel(2340000)[:,:n].copy()
    a=load(CACHE/'dev192.npz')
    ref=a['hits'][:,:n].sum(2)/a['n']
    var=ref*(1-ref)*a['n']/(a['n']-1)
    compare=[]
    for name,art in [('standard',rule()),('brute',rule(split=-6)),('nosplit',rule(split=0)),('coarse',rule(gain=0)),
                     ('loose',rule(lo=(.06,.22,.7),hi=(.03,.16,.7),tied=.06,follow=.06, gain=.25))]:
        tm=time.perf_counter()
        y,c,_=solve(w,g,art,cap)
        us=(time.perf_counter()-tm)/y.size*1e6
        yy,cc,_=solve(w,g,art,cap,trace=True)
        assert np.max(abs(yy-y))<1e-5
        compare.append(y)
        dd=(y-ref)**2-var/a['n']
        print(name, round(us,1),'us',np.round(dd.mean(1)/(var*2880/cap).mean(1),4),
              np.round((y-ref).mean(1)*1000,3),'used',np.mean(c[:,:,0])/cap,
              'early',np.mean(c[:,:,1]<len(f)), 'sp',np.mean(cc[:,:,10])/cap,
              'per face',np.round(cc.mean((0,1))/c[:,:,1].mean(),2),flush=True)
        if n<5 and name in ('brute','standard'):
            t,tc,u=solve(w,g,art,rays=True)
            z0,_,_,v=run(w,f,[art],True,z)
            print('vs full masks / clipped chord, max mean delta',np.abs(t-z0[:,:,0]).max(),
                  np.abs(u[...,0]-v[:,:,:,0,0]).max(), np.sum(u[...,1]!=v[:,:,:,0,1]))
    print('max difference accelerated and ordinary mid',np.max(abs(compare[0]-compare[1])))


if __name__=='__main__':
    study(*map(int,sys.argv[1:]))
