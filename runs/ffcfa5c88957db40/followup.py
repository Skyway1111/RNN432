"""Post hoc checks of pulse timing and the midpoint approximation."""
from concurrent.futures import ThreadPoolExecutor
import sys
import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from design import finite,folded_covariance,transport
from engine import draw,evolve
from experiment import H,N,stream,table
from law import EYE,adjoint,forecast,grid,stats
from observe import compare
from report import Stats,U
from run import SPLITS,block,digest,rows,starts


def pulse(args):
    name,p,o=args
    i=int(p['idx'])
    t=SPLITS[name][0]
    dev=name=='dev'
    x=draw(stream(2225000,i,t,0,1,dev),1,2)
    coin=stream(2224000,i,t,0,1,dev).choice([-1,1])
    rules=p['local'][:2]
    w=evolve(p['state'],t,x,coin*np.stack([-rules,rules])[:,:,None,:])
    rng=stream(2225000,i,t,0,2,dev)
    prev=0
    result=[]
    for k,stop in enumerate((16,64,160)):
        w=evolve(w,t+1+prev,draw(rng,stop-1-prev))
        z=compare(w[...,0,:],i%3)
        z[:,[0,5,7]]*=coin
        np.testing.assert_array_equal(z,o['paths'][k,:2])
        w=evolve(w,t+stop,draw(rng,1))
        z=compare(w[...,0,:],i%3)
        z[:,[0,5,7]]*=coin
        result.append(z)
        prev=stop
    return np.stack(result)


def midpoint(args):
    name,p,o=args
    i=int(p['idx'])
    t=SPLITS[name][0]
    def rng(k):
        return stream(2223000,i,t,k,0,name=='dev')
    L=forecast(p['state'],t,N+H,lambda w,k:stats(w,grid(rng(k),12),1024))
    np.testing.assert_array_equal(p['w'],L.w[-1])
    F=adjoint(L,EYE)
    pre=transport(F[:N],L.C[:N])
    rec=transport(F[N:],L.C[N:])
    d=np.sign(p['rules'][1])
    K=folded_covariance(L.C[:N])*d[:,:,None]*d[:,None,:]
    spread=np.stack([.5*transport(F[:N],K)+pre+2*rec,2*(pre+rec)])
    np.testing.assert_allclose(np.trace(spread,axis1=1,axis2=2),p['var'][[1,0],3],rtol=1e-12,atol=1e-24)
    noise=ndtri(qmc.Sobol(64,seed=rng(501)).random_base2(5))
    noise=np.concatenate([noise,-noise])
    actual=o['indep'][[1,0],U]
    fixed=p['pop'][1:,U]
    random=np.array([table(finite(p['w'],v/4,v,np.zeros(32),noise),i%3)[U] for v in spread])
    return np.stack([actual,fixed,random])


def run(name,fn,limit):
    begin=time.process_time()
    data=[]
    with ThreadPoolExecutor(2) as pool:
        for j in starts(name):
            p,o=(rows(block(name,phase,j)) for phase in ('forecast','observe'))
            jobs=[(name,x,y) for x,y in zip(p,o)][:limit-len(data)]
            data.extend(pool.map(fn,jobs))
            if len(data)>=limit:
                break
    v=np.stack(data)
    print(name,fn.__name__,len(v),'seal',digest({fn.__name__:v}),'CPU',time.process_time()-begin,flush=True)
    s=Stats(len(v),SPLITS[name][0],500 if name=='dev' else 20000)
    if fn==pulse:
        s.section('Ordinary steps after first shock. One local panel per start')
        for j,stop in enumerate((16,64,160)):
            n,a=v[:,j].transpose(1,0,2)
            s.add(f'+{stop} J D × coin',a[:,0])
            s.add(f'+{stop} J/N mean |D|',abs(a[:,0]),abs(n[:,0]))
            s.add(f'+{stop} J/N mean U',a[:,U],n[:,U])
    else:
        s.section('Post hoc independent U check with random midpoint')
        for k,label in enumerate(('actual','fixed midpoint','random midpoint')):
            s.add(label+' A/N U',v[:,k,0],v[:,k,1])
        for k,label in enumerate(('A','N')):
            actual,fixed,random=v[:,:,k].T
            s.add(label+' fixed midpoint U / actual',fixed,actual)
            s.add(label+' random midpoint U / actual',random,actual)
            s.add(label+' random/fixed MAE',abs(random-actual),abs(fixed-actual))
    s.show()


if __name__=='__main__':
    if sys.argv[1]=='dev':
        for fn in (pulse,midpoint):
            run('dev',fn,4)
    else:
        fn={'pulse':pulse,'midpoint':midpoint}[sys.argv[1]]
        for name in ('primary','late'):
            run(name,fn,SPLITS[name][2] if fn==pulse else 256)
