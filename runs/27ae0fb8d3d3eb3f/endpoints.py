"""All sixteen one-sided predictions, oriented above their registered cutoffs."""
import numpy as np
from spec import *
from score import METRICS

def columns(scores):
    def value(arm,metric='Y',time=128,age=65536):
        return scores[age][:,GRID.index(time),ARMS.index(arm),METRICS.index(metric)]
    def contrast(a,b,metric='Y',time=128,age=65536):
        return value(a,metric,time,age)-value(b,metric,time,age)
    return [
        ('P1 onset M-D Y',.012,contrast('M','D',time=0)),
        ('P1 onset T-D Y',.008,contrast('T','D',time=0)),
        ('P1 onset M-S Y',.018,contrast('M','S',time=0)),
        ('P2 +128 M-D Y',.005,contrast('M','D')),
        ('P2 +128 T-D Y',0,contrast('T','D')),
        ('P2 +128 M-N Y',0,contrast('M','N')),
        ('P2 +128 M-pM Y',0,contrast('M','pM')),
        ('P2 +128 t-d Y',0,contrast('t','d')),
        ('P3 +128 eT-eD Y',0,contrast('eT','eD')),
        ('P4 +128 N-M iid',0,contrast('N','M','acc')),
        ('P4 +128 M-N record',0,contrast('M','N','H')),
        ('P4 +128 M wrong-to-wrong',.003,value('M','wrong')),
        ('P5 +512 M-D Y',0,contrast('M','D',time=512)),
        ('P5 M-D +128 minus +2560',0,contrast('M','D')-contrast('M','D',time=2560)),
        ('P6 16384 onset M-D Y',.008,contrast('M','D',time=0,age=16384)),
        ('P6 onset T-D later-earlier',0,contrast('T','D',time=0)-contrast('T','D',time=0,age=16384))]

def resampling(n=COUNT,offset=0):
    return np.random.default_rng(START+7900+offset).multinomial(n,np.full(n,1/n),size=20_000)/n

def bounds(values,boot):
    estimate = values.mean(0)
    rep = boot@values
    scale = rep.std(0,ddof=1)
    cv = np.quantile((np.abs(rep-estimate)/np.maximum(scale,1e-30)).max(1),.95)
    return cv,np.stack([estimate,estimate-cv*scale,estimate+cv*scale],axis=-1)

def compare(rows,offset=0):
    boot = resampling(offset=offset)
    names,threshold,effects = zip(*rows)
    x = np.stack(effects,axis=1)
    assert x.shape==(COUNT,(16,11,8,7)[offset])
    cv,interval = bounds(x,boot)
    print(f'Joint central 95% start bootstrap, max standardized critical {cv:.6f}')
    print('All predictions oriented >bound. Counts strictly better / equal / worse than zero.')
    flags = []
    for i,(name,cut,(m,l,h)) in enumerate(zip(names,threshold,interval)):
        status = 'pass' if l>cut else 'opposite' if h<cut else 'unresolved'
        flags.append(status)
        print(f'{name:29s} >{cut:.3f}  {m:+.6f} [{l:+.6f},{h:+.6f}] {status:10s} {(x[:,i]>0).sum()}/{(x[:,i]==0).sum()}/{(x[:,i]<0).sum()}')
    print('pass,opposite,unresolved',*(flags.count(k) for k in ('pass','opposite','unresolved')))
    return interval

def acquire(key,rep):
    return {age:np.concatenate([read(file('test',j,age,rep))[key] for j in range(COUNT//GROUP)]) for age in AGES}

if __name__=='__main__':
    import sys
    compare(columns(acquire('scores',int(sys.argv[1]))))
