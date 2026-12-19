"""Match sample size, loss, initialization and iteration cap across teacher ages."""
from time import process_time
import sys
import numpy as np
from data import choices, digest, normal, weights
from fit import FRESH
from learn import scores
from stats import cluster, header, row
from student import Design

TIMES = (1024,4096,16384,32768,65536)


def fixed(dev):
    seeds = (1779930,1779931) if dev else (1762003,1767050)
    n = 2048 if dev else 32768
    names = ('s0','s1') if dev else FRESH
    x,t = [normal(s,n) for s in seeds]
    task = t.argsort(1)[:,-2]
    print('fixed PCG64 calibration/test',seeds,'n',n,'P,T CE no prior 46 steps')
    designs = {k:Design(x,k,0.) for k in ('P','T')}
    rates = []
    draws = np.random.default_rng(1770001).integers(len(names),size=(20000,len(names)))
    for step in TIMES:
        rows = []
        for name in names:
            w = weights(name,step)
            y = choices(w,x)
            ps = {}
            for k,d in designs.items():
                coef,log = d.fit(y,46,2e-6,0)
                ps[k] = scores(t,k,0,coef).argmax(1)
                print('fixed fit',step,name,k,'it/evals/loss/gmax',*log,'sha16',digest(coef))
            teacher = choices(w,t)
            v = [np.mean(teacher==task)]
            for k,p in ps.items():
                r = row(f'fixed {step} {name} {k}',teacher,task,p,keep=True)
                v.extend(r[j].v for j in ('A','R','Q'))
            rows.append([*v,v[4]-v[1]])
        z = np.array(rows)
        rates.append(z)
        for j,key in enumerate(('netTask','P A','P R','P Q','T A','T R','T Q','T-P A')):
            cluster(f'fixed {step} {key}',z[:,j],draws)
    for a,b in ((2,0),(4,2)):
        for j,key in ((1,'P A'),(-1,'T-P A')):
            cluster(f'fixed {TIMES[a]} minus {TIMES[b]} {key}',rates[a][:,j]-rates[b][:,j],draws)


if __name__=='__main__':
    start = process_time()
    header()
    fixed(sys.argv[1]=='dev')
    print('fixedCPU',round(process_time()-start,3))
