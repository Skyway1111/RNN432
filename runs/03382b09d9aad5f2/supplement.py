"""Exploratory paired uncertainty for the restricted interventions and analytic certificates."""
import numpy as np
from data import HERE,ROOT,rng


def measurements(prefix,ids):
    with np.load(HERE/(prefix+'.npz')) as a:
        truth = a['stats']
        counts = a['counts']
    g = rng(ROOT+9020)
    boots = np.concatenate([g.multinomial(m,[1/m]*m,size=20000) for m in (176,128)],1)
    def ratio(name,numer,denom):
        x,y = numer.sum(1),denom.sum(1)
        val = x.sum()/y.sum()
        lo,hi = np.quantile((boots@x)/(boots@y),[.025,.975])
        print(f'{name:46s} {x.sum():5d}/{y.sum():5d} {val:.7f} [{lo:.7f}, {hi:.7f}]')
    for mode,col in ids:
        with np.load(HERE/(mode+'.npz')) as f:
            flags,native,final = f['flags'],f['native'],f['final']
        gain = ~native&final
        ok = counts[:,:,col,0]>0
        assert np.array_equal(ok,flags[:,:,3]>0)
        method = counts[:,:,col,1]
        total = np.ones_like(ok)
        pair = flags[:,:,4]>0
        axis = (flags[:,:,5:]>0).any(2)
        simple = (method==2)|(method==3)
        assert not np.any(axis&ok)
        assert not np.any(pair&axis)
        print('\n',mode,'all entries are exploratory pointwise 95% percentile bands, paired by start')
        ratio('original lost solely to outsiders',truth[:,:,col,1]&~native,total)
        ratio('oracle lost solely to outsiders',pair&~ok,total)
        ratio('either order impossible | infeasible',(flags[:,:,5:7]>0).any(2),~ok)
        ratio('either arrival impossible | infeasible',(flags[:,:,7:]>0).any(2),~ok)
        ratio('any of four analytic cuts | infeasible',axis,~ok)
        ratio('single or any pair subset | infeasible',simple,~ok)
        ratio('false possible by these simple cuts',~ok&~simple,total)
        if not gain.any():
            continue
        ratio('reachable given later gain',ok&gain,gain)
        ratio('four analytic cuts | infeasible gain',axis&gain,~ok&gain)
        ratio('offset | free repairs',(flags[:,:,0]>0)&~native,~native&ok)
        ratio('unchanged each D term & mask | free repairs',(flags[:,:,1]>0)&~native,~native&ok)
        ratio('unchanged mask | free repairs',(flags[:,:,2]>0)&~native,~native&ok)
        if mode not in ('restrict','rrepeat'):
            continue
        fixed,unlimited = truth[:,:,col,6],truth[:,:,col,7]
        ratio('bounded K>T yet impossible',fixed&~ok,total)
        ratio('bounded K<=T yet possible',~fixed&ok,total)
        ratio('free K>T yet impossible in d=1 box',unlimited&~ok,total)
        ratio('free K<=T yet possible in d=1 box',~unlimited&ok,total)
        ratio('free K>T | G',unlimited&gain,gain)
        ratio('net gain ratio if free K and fixed T',unlimited.astype(int)-native,final.astype(int)-native)
        ratio('repairs absent at terminal',ok&~native&~final,ok&~native)
        with np.load(HERE/('lock_'+mode+'.npz')) as extra:
            locks = extra['lock']
        for k,label in enumerate(['D held exactly','D nonincreasing']):
            x = locks[:,:,k]
            assert not (x==0).any()
            ratio(label+' | G',(x>0)&gain,gain)
            ratio(label+' | reachable G',(x>0)&gain,gain&ok)
            ratio(label+' | free repairs',(x>0)&~native,~native&ok)


if __name__=='__main__':
    measurements('main',[('restrict',1),('rsmall',0),('rmid',4),('rfinal',5)])
    measurements('repeat',[('rrepeat',1)])
